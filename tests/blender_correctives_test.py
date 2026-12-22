"""Headless test of Clothing Correctives (blender/clothing_correctives.py) on an assembled character.

blender -b --factory-startup --python tests/blender_correctives_test.py -- <ArchetypeDNA folder> <out folder>

A garment (the body pushed out 5 mm) is bound to the rig and the left elbow is bent into one of the body's poses
(lowerarm_l_in_90). Sculpt Garment makes the copy in that pose; the test pushes the copy out near the elbow (the fix)
and applies it. Checks: in the pose the garment shows the sculpted shape; at rest the fix plays nothing and the
garment is as before; half way it plays by the pose's weight; sculpting again adds to the fix, and a kept copy applied
again only what is new on it; refusals change nothing; Remove takes it off; Export to Unreal writes the fix as a morph
target named after the pose.
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, clothing_correctives as CC, export_ue, meshio as MIO, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
POSE = "lowerarm_l_in_90"
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


def shown(obj):
    graph = ctx.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    me = ev.to_mesh()
    co = MIO.positions(me, np.float64) @ np.array(obj.matrix_world.to_3x3()).T + np.array(obj.matrix_world.translation)
    ev.to_mesh_clear()
    return co


def activate(obj):
    for o in ctx.view_layer.objects:
        o.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj


reset_scene()
mfb.register()
ctx = bpy.context
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="C", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
body = bind.character_mesh(arm, "body")
dna = rig.runtime(arm, "body").dna
solver = next(i for i, s in enumerate(dna.rbf.solvers) if POSE in [dna.rbf.poses[p].name for p in s.pose_indices])
s = dna.rbf.solvers[solver]
k = len(s.raw_control_indices)
targets = np.asarray(s.raw_control_values, np.float64).reshape(-1, k)
target = targets[[dna.rbf.poses[p].name for p in s.pose_indices].index(POSE)]
joint = dna.definition.raw_control_names[s.raw_control_indices[0]].split(".")[0]
size = float(np.ptp(MIO.positions(body.data, np.float64), axis=0).max())
mm = 0.1 if size > 50 else 0.001            # a millimetre in scene units


def pose_elbow(t: float):
    """The driver joint t of the way from rest to the pose's rotation, the rig run."""
    pb = arm.pose.bones[joint]
    pb.rotation_mode = "QUATERNION"
    x, y, z, w = target[:4]
    pb.rotation_quaternion = Quaternion().slerp(Quaternion((w, x, y, z)), t)
    ctx.view_layer.update()
    rig.update_body(arm, force=True)
    ctx.view_layer.update()


try:
    me = body.data.copy()
    garment = bpy.data.objects.new("Shirt", me)
    ctx.scene.collection.objects.link(garment)
    garment.vertex_groups.clear()
    garment.matrix_world = body.matrix_world.copy()
    MIO.set_positions(me, MIO.positions(me, np.float64) + 5 * mm * MIO.vertex_normals(me, np.float64))
    me.update()
    bind.bind_meshes(arm, [garment])
    rest_shown = shown(garment)

    # --- refusals
    loose = bpy.data.objects.new("Loose", bpy.data.meshes.new("Loose"))
    ctx.scene.collection.objects.link(loose)
    activate(loose)
    r = run(bpy.ops.mfb.corrective_sculpt)
    check("Sculpt Garment refuses a mesh that isn't bound to the body", "Bind to Body" in str(r), r)
    activate(garment)
    r = run(bpy.ops.mfb.corrective_sculpt)
    check("Sculpt Garment refuses the body at rest (no pose)", "none of its poses" in str(r), r)
    pose_elbow(1.0)
    weights = rig.pose_weights(rig.runtime(arm, "body"))
    check(f"bending {joint} to the pose's rotation puts the body in {POSE}", weights[POSE] > 0.9,
          f"{weights[POSE]:.3f}")
    ctx.scene.mfb_correctives.pose = "calf_l_back_90"
    r = run(bpy.ops.mfb.corrective_sculpt)
    check("Sculpt Garment refuses a pose the body is barely in", "barely in" in str(r), r)
    mod = garment.modifiers.new("Displace", "DISPLACE")
    ctx.scene.mfb_correctives.pose = ""
    r = run(bpy.ops.mfb.corrective_sculpt)
    check("Sculpt Garment refuses a garment another modifier moves", "turn those off" in str(r), r)
    garment.modifiers.remove(mod)
    check("refusals made nothing", not [o for o in bpy.data.objects if o.name.startswith(CC.PREFIX)]
          and garment.data.shape_keys is None)

    # --- sculpt, in the strongest pose
    activate(garment)
    posed = shown(garment)
    r = run(bpy.ops.mfb.corrective_sculpt)
    copy = ctx.active_object
    check("Sculpt Garment makes the copy in the pose, the strongest one picked",
          r == {"FINISHED"} and copy.name == f"{CC.PREFIX}Shirt" and copy[CC.PROP_COPY]["pose"] == POSE, r)
    check("the copy is where the garment shows", np.abs(shown(copy) - posed).max() < 1e-4 * size)
    check("the garment is hidden while the copy lies on it", garment.hide_get())

    elbow = np.array(arm.matrix_world @ arm.pose.bones[joint].head)
    cme = copy.data
    cco = MIO.positions(cme, np.float64)
    cw = cco @ np.array(copy.matrix_world.to_3x3()).T + np.array(copy.matrix_world.translation)
    near = np.linalg.norm(cw - elbow, axis=1) < 60 * mm
    push = np.where(near[:, None], 3 * mm * MIO.vertex_normals(cme, np.float64), 0.0)
    MIO.set_positions(cme, cco + push)
    cme.update()
    sculpted = shown(copy)
    r = run(bpy.ops.mfb.corrective_apply)
    check("Apply finishes, the copy is gone and the garment selected again",
          r == {"FINISHED"} and not [o for o in bpy.data.objects if o.name.startswith(CC.PREFIX)]
          and ctx.active_object == garment and not garment.hide_get(), r)
    kb = garment.data.shape_keys.key_blocks.get(POSE)
    check("the fix is a shape key named after the pose, listed on the garment",
          kb is not None and list(garment[rig.PROP_CORRECTIVES]) == [POSE])
    off = np.linalg.norm(MIO.key_positions(kb, np.float64) - MIO.key_positions(kb.relative_key, np.float64), axis=1)
    check("only the sculpted points move in the key", (off[~near] == 0).all() and (off[near] > 0).any(),
          f"{int((off > 0).sum())} of {int(near.sum())} sculpted points moved")
    check("in the pose the key plays at the pose's weight", abs(kb.value - weights[POSE]) < 1e-6, f"{kb.value:.4f}")
    err = np.abs(shown(garment) - sculpted).max()
    check("in the pose the garment shows the sculpted shape", err < 0.01 * mm, f"{err / mm:.5f} mm")

    pose_elbow(0.0)
    check("at rest the fix plays nothing and the garment is as before",
          kb.value == 0.0 and np.abs(shown(garment) - rest_shown).max() < 0.01 * mm)
    for t in (0.97, 0.94, 0.9, 0.85, 0.8):       # nearer the rest, the pose next to it (in_75) takes over
        pose_elbow(t)
        half = rig.pose_weights(rig.runtime(arm, "body"))[POSE]
        if 0.05 < half < 0.95:
            break
    check("part way, the fix plays by the pose's weight", 0.0 < half < 1.0 and abs(kb.value - half) < 1e-6,
          f"weight {half:.3f}, key {kb.value:.3f}")

    # --- sculpt more and apply again: it adds up
    pose_elbow(1.0)
    activate(garment)
    ctx.scene.mfb_correctives.pose = POSE
    r = run(bpy.ops.mfb.corrective_sculpt)
    copy = ctx.active_object
    check("Sculpt Garment again shows the fix on the copy", np.abs(shown(copy) - sculpted).max() < 0.01 * mm)
    cme = copy.data
    MIO.set_positions(cme, MIO.positions(cme, np.float64) + push)
    cme.update()
    sculpted2 = shown(copy)
    ctx.scene.mfb_correctives.keep_copy = True
    r = run(bpy.ops.mfb.corrective_apply)
    err = np.abs(shown(garment) - sculpted2).max()
    check("a second sculpt adds to the fix", r == {"FINISHED"} and err < 0.01 * mm, f"{err / mm:.5f} mm")
    check("Keep Copy keeps the copy, hidden", copy.name in bpy.data.objects and copy.hide_get())
    kept = MIO.key_positions(kb, np.float64)
    for time in ("again", "a third time"):
        activate(copy)
        r = run(bpy.ops.mfb.corrective_apply)
        moved = np.abs(MIO.key_positions(kb, np.float64) - kept).max()
        check(f"applying the kept copy {time}, unchanged, leaves the key as it is", r == {"FINISHED"}
              and moved < 0.001 * mm, f"{moved / mm:.5f} mm")
    MIO.set_positions(cme, MIO.positions(cme, np.float64) + push)
    cme.update()
    sculpted3 = shown(copy)
    activate(copy)
    r = run(bpy.ops.mfb.corrective_apply)
    err = np.abs(shown(garment) - sculpted3).max()
    check("sculpting more on the kept copy: the garment shows the copy's shape", r == {"FINISHED"} and err < 0.01 * mm,
          f"{err / mm:.5f} mm")
    activate(garment)
    run(bpy.ops.mfb.corrective_remove, pose=POSE)
    activate(copy)
    r = run(bpy.ops.mfb.corrective_apply)
    err = np.abs(shown(garment) - sculpted3).max()
    check("... and also once Remove Corrective took the fix off", r == {"FINISHED"} and err < 0.01 * mm,
          f"{err / mm:.5f} mm")
    bpy.data.objects.remove(copy)

    # --- export: the fix is a morph target named after the pose
    fbx = out / "garment.fbx"
    export_ue.export_character_fbx(fbx, arm, [garment])
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    names = {kb.name for o in imported if o.data.shape_keys for kb in o.data.shape_keys.key_blocks}
    check("Export to Unreal writes the fix as a morph target named after the pose", POSE in names, sorted(names))
    on = [kb.value for o in imported if o.data.shape_keys for kb in o.data.shape_keys.key_blocks if kb.name == POSE]
    posed_value = garment.data.shape_keys.key_blocks[POSE].value
    check("... off in the file, though the pose has it on here: the file is the character at rest",
          on == [0.0] and posed_value > 0.9, f"{on}, {posed_value:.2f} here")
    for o in imported:
        bpy.data.objects.remove(o)

    # --- remove
    activate(garment)
    r = run(bpy.ops.mfb.corrective_remove, pose=POSE)
    check("Remove Corrective takes the key and the list entry off",
          r == {"FINISHED"} and garment.data.shape_keys.key_blocks.get(POSE) is None
          and rig.PROP_CORRECTIVES not in garment, r)
    check("the panel draws", CC.MFB_PT_correctives.bl_parent_id == "MFB_PT_assembler")
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)

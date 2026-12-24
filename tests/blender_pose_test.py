"""Headless test of the Pose Editor operators.

blender -b --factory-startup --python tests/blender_pose_test.py -- <archetype_folder> <out_dir>
"""
import math
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import dna_edit as E  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "pose_test.blend"))     # working copies go next to it
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="P", materials=False))
arm = res["armatures"]["body"]
st = bpy.context.scene.mfb_pose
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def select(name):
    st.solver_index = [s.name for s in st.solvers].index(name)


def select_pose(name):
    st.pose_index = [p.name for p in st.poses].index(name)


def select_bones(*names, active=None):
    for pb in arm.pose.bones:
        if hasattr(pb, "select"):
            pb.select = pb.name in names
        else:
            pb.bone.select = pb.name in names
    if active:
        arm.data.bones.active = arm.data.bones[active]


def reset_pose():
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0); pb.rotation_euler = (0, 0, 0); pb.location = (0, 0, 0)
    bpy.context.view_layer.update()


def dna():
    return pose_ui.working_dna(arm, "body")


try:
    st.armature = arm; st.kind = "body"
    check("unpack", bpy.ops.mfb.pose_unpack() == {"FINISHED"} and len(st.solvers) == 72,
          f"{len(st.solvers)} solvers, {len(st.twists)} twist/swing setups")

    # --- edit an existing pose
    select("upperarm_l_UERBFSolver"); select_pose("upperarm_l_out_85")
    check("drivers and driven joints listed", [d.name for d in st.drivers] == ["upperarm_l"] and len(st.driven) > 0,
          f"driven: {[d.name for d in st.driven][:4]}")
    bpy.ops.mfb.pose_edit()
    joint = st.driven[0].name
    pb = arm.pose.bones[joint]
    before = pb.location.copy()
    pb.location.z += 0.01                                   # nudge 1 cm
    check("live rig paused while editing", arm.get(rig.PROP_EDITING) == "body")
    bpy.ops.mfb.pose_update()
    bpy.ops.mfb.pose_finish()
    bpy.context.view_layer.update(); rig.update_rig(arm, force=True)
    after = arm.pose.bones[joint].location
    check("updated pose reproduces the edit through RigLogic", abs((after - before).z - 0.01) < 1e-4,
          f"{joint} z moved {(after - before).z * 100:.2f} cm")
    working = Path(arm[rig.PROP_BODY_DNA])     # <name>_edit.dna, or <name>_edit_<n>.dna if that name is taken
    check("working copy written next to the .blend", working.parent.resolve() == out.resolve()
          and (working.stem.endswith("_edit") or working.stem.rpartition("_edit_")[2].isdigit())
          and working.exists(), working.name)

    # --- new solver + pose
    reset_pose()
    select_bones("lowerarm_l", active="lowerarm_l")
    st.new_name = "lowerarm_l_test_UERBFSolver"
    bpy.ops.mfb.pose_new_solver()
    select("lowerarm_l_test_UERBFSolver")
    lower = arm.pose.bones["lowerarm_l"]; lower.rotation_mode = "QUATERNION"
    lower.rotation_quaternion = Quaternion((0, 0, 1), math.radians(70))
    target_bone = "lowerarm_correctiveRoot_l"
    arm.pose.bones[target_bone].location = (0, 0.02, 0)
    select_bones(target_bone)
    st.new_name = "lowerarm_l_bend_70"
    arm[rig.PROP_EDITING] = "body"                          # hold the rig while posing by hand
    bpy.ops.mfb.pose_create()
    del arm[rig.PROP_EDITING]
    reset_pose(); rig.update_rig(arm, force=True)
    rest_loc = arm.pose.bones[target_bone].location.copy()
    lower.rotation_quaternion = Quaternion((0, 0, 1), math.radians(70))
    bpy.context.view_layer.update(); rig.update_rig(arm, force=True)
    moved = (arm.pose.bones[target_bone].location - rest_loc).length
    check("new solver + pose drive the corrective", abs(moved - 0.02) < 2e-3, f"moved {moved * 100:.2f} cm")

    # --- mirror, in-betweens, copy/paste, multiplier, mute, rename, delete
    select("upperarm_l_UERBFSolver"); select_pose("upperarm_l_out_85")
    bpy.ops.mfb.pose_mirror()
    names = [p.name for p in dna().rbf.poses]
    r_si = E.solver_index(dna(), "upperarm_r_UERBFSolver")
    check("mirror makes upperarm_r_out_85 on the right solver", "upperarm_r_out_85" in names and
          names.index("upperarm_r_out_85") in [int(p) for p in dna().rbf.solvers[r_si].pose_indices])
    select("upperarm_l_UERBFSolver"); select_pose("upperarm_l_out_85")
    bpy.ops.mfb.pose_inbetweens()
    check("in-between generated", "upperarm_l_out_85_ib50" in [p.name for p in dna().rbf.poses])
    select_pose("upperarm_l_out_85"); bpy.ops.mfb.pose_copy()
    select_pose("upperarm_l_back_45"); bpy.ops.mfb.pose_paste()
    a = E.joint_column(dna(), E.pose_control(dna(), [p.name for p in dna().rbf.poses].index("upperarm_l_out_85")))
    b = E.joint_column(dna(), E.pose_control(dna(), [p.name for p in dna().rbf.poses].index("upperarm_l_back_45")))
    check("copy/paste driven transforms", set(a) == set(b) and all(np.allclose(a[j], b[j]) for j in a))
    bpy.ops.mfb.pose_scale(value=0.5)
    check("multiplier", abs(dna().rbf.poses[st.poses[st.pose_index].index].scale - 0.5) < 1e-6)
    # --- a save that fails, then the same edit again
    file, held = Path(arm[rig.PROP_BODY_DNA]), Path(arm[rig.PROP_BODY_DNA]).read_bytes()
    listed = sorted(p.name for p in out.iterdir())
    away = file.with_name("away.dna")
    for what, name, gone in (("the file can't be written", "write_dna", False),
                             ("it can't be put in place", "replace", False),
                             ("it is gone and can't be written", "write_dna", True)):
        if gone:
            file.rename(away)
        holder = pose_ui if name == "write_dna" else pose_ui.os
        real = getattr(holder, name)

        def fail(*_a, **_k):
            raise PermissionError("the disk is full")
        setattr(holder, name, fail)
        op = SimpleNamespace(value=0.25, ctx=lambda c: pose_ui._PoseOp.ctx(None, c))
        try:                                    # not through bpy.ops, which would print a traceback
            err = ""
            pose_ui.MFB_OT_pose_scale.execute(op, bpy.context)
        except OSError as exc:
            err = str(exc)
        finally:
            setattr(holder, name, real)
            if gone:
                away.rename(file)
        pose = [p.name for p in dna().rbf.poses].index("upperarm_l_back_45")
        check(f"when {what}, the error says so and the working copy is as it was, with nothing left next to it",
              "the disk is full" in err and file.read_bytes() == held and Path(arm[rig.PROP_BODY_DNA]) == file
              and sorted(p.name for p in out.iterdir()) == listed, err[-200:] or "ran")
        check("and the working DNA doesn't have the edit any more", abs(dna().rbf.poses[pose].scale - 0.5) < 1e-6,
              f"{dna().rbf.poses[pose].scale}")
    other = [p.name for p in dna().rbf.poses].index("upperarm_l_out_85")
    select_pose("upperarm_l_out_85")
    bpy.ops.mfb.pose_scale(value=0.75)
    scales = [read_dna(arm[rig.PROP_BODY_DNA], geometry=False).rbf.poses[p].scale for p in (pose, other)]
    check("so that the next edit of another pose doesn't save it", np.allclose(scales, [0.5, 0.75]), str(scales))
    select_pose("upperarm_l_back_45")
    bpy.ops.mfb.pose_scale(value=0.25)
    kept = Path(arm[rig.PROP_BODY_DNA])
    check("the same edit is then saved, in a working copy of its own, the one before as it was",
          kept != file and file.read_bytes() == held
          and abs(read_dna(kept, geometry=False).rbf.poses[pose].scale - 0.25) < 1e-6, kept.name)
    if bpy.app.background:                  # in a window, undo would stop the test runner
        bpy.ops.ed.undo_push(message="Before")
        bpy.ops.mfb.pose_scale(value=0.6)
        edited, name = Path(arm[rig.PROP_BODY_DNA]), arm.name
        bpy.ops.ed.undo_push(message="Multiplier")
        bpy.ops.ed.undo()
        arm, st = bpy.data.objects[name], bpy.context.scene.mfb_pose
        check("undo gives back the DNA too: the file from before, as it was, in the editor and the live rig",
              Path(arm[rig.PROP_BODY_DNA]) == kept and abs(dna().rbf.poses[pose].scale - 0.25) < 1e-6
              and abs(read_dna(kept, geometry=False).rbf.poses[pose].scale - 0.25) < 1e-6
              and Path(rig.runtime(arm, "body").dna.path) == kept, f"{dna().rbf.poses[pose].scale}")
        bpy.ops.ed.redo()
        arm, st = bpy.data.objects[name], bpy.context.scene.mfb_pose
        check("and redo gives back the edit", Path(arm[rig.PROP_BODY_DNA]) == edited
              and abs(dna().rbf.poses[pose].scale - 0.6) < 1e-6 and Path(rig.runtime(arm, "body").dna.path) == edited)
    bpy.ops.mfb.pose_mute()
    check("mute solver", "upperarm_l_UERBFSolver" in list(arm.get(rig.PROP_MUTED, [])))
    bpy.ops.mfb.pose_mute()
    select_pose("upperarm_l_out_85_ib50"); st.new_name = "upperarm_l_out_42"
    bpy.ops.mfb.pose_rename()
    check("rename", "upperarm_l_out_42" in [p.name for p in dna().rbf.poses])
    n_before = len(dna().rbf.poses)
    select_pose("upperarm_l_out_42"); bpy.ops.mfb.pose_delete()
    check("delete pose", len(dna().rbf.poses) == n_before - 1)

    # --- twist setup, find/replace, validation, export, upgrade
    select_bones("upperarm_twist_01_l", "upperarm_twist_02_l", "upperarm_l", active="upperarm_l")
    n_tw = len(dna().twist_swing.twists)
    bpy.ops.mfb.twist_default(swing=False)
    check("default twist setup", len(dna().twist_swing.twists) == n_tw + 1, st.twists[-1].name)
    st.search, st.replace, st.use_regex = r"_test_", "_t_", True
    bpy.ops.mfb.pose_find_replace()
    check("find and replace", "lowerarm_l_t_UERBFSolver" in [s.name for s in dna().rbf.solvers])
    bpy.ops.mfb.pose_validate(target="RIGLOGIC")
    bpy.ops.mfb.pose_validate(target="MHC")
    errors = [m.text for m in st.log if m.level == "ERROR"]
    check("validation: no errors", not errors, "; ".join(errors)[:200])
    st.export_path = str(out / "exported_body.dna")
    bpy.ops.mfb.pose_export(geometry=True)
    back = read_dna(out / "exported_body.dna")
    check("export writes the edits", "lowerarm_l_bend_70" in [p.name for p in back.rbf.poses]
          and len(back.meshes) == 4)
    st.selected_only = True
    select("lowerarm_l_t_UERBFSolver")
    st.export_path = str(out / "exported_selected.dna")
    bpy.ops.mfb.pose_export(geometry=False)
    sel = read_dna(out / "exported_selected.dna")
    original = read_dna(scan.body)
    check("export selected solver onto the original", "lowerarm_l_bend_70" in [p.name for p in sel.rbf.poses]
          and "upperarm_r_out_85" in [p.name for p in sel.rbf.poses]
          and len(sel.rbf.solvers) == len(original.rbf.solvers) + 1)
    old = read_dna(scan.body, geometry=False); old.version = (2, 3)
    old.layer_order = [x for x in old.layer_order if x[0] in ("desc", "defn", "bhvr", "geom", "mlbh")]
    write_dna(old, out / "old.dna")
    bpy.ops.mfb.dna_upgrade(filepath=str(out / "old.dna"))
    check("upgrade DNA file", read_dna(out / "old_v25.dna", geometry=False).version == (2, 5))

    # --- Finish Editing lets the rig that Edit Selected held run again, whatever the Pose Editor shows by then.
    # A character with a head rig and a body rig of their own, as the Character Assembler makes it by default
    split = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Q", materials=False,
                                     blend_shapes=False, combine_skeletons=False))["armatures"]
    body_arm, head_arm = split["body"], split["head"]
    st.selected_only = False
    st.armature, st.kind = body_arm, "body"
    select("upperarm_l_UERBFSolver"); select_pose("upperarm_l_out_85")
    bpy.ops.mfb.pose_edit()
    st.armature, st.kind = head_arm, "head"                 # another rig picked before Finish Editing
    bpy.ops.mfb.pose_finish()
    held = body_arm.get(rig.PROP_EDITING)
    check("Finish Editing with another rig picked lets the body rig that Edit Selected held run again",
          head_arm != body_arm and held is None and not st.editing and rig.update_body(body_arm, force=True),
          f"held: {held}, editing: {st.editing}")
    if held:
        del body_arm[rig.PROP_EDITING]
    st.armature, st.kind = body_arm, "body"
    select("upperarm_l_UERBFSolver"); select_pose("upperarm_l_out_85")
    bpy.ops.mfb.pose_edit()
    es = bpy.context.scene.mfb_expr
    es.armature = head_arm
    bpy.ops.mfb.expr_refresh()
    was = head_arm["mfb_head_dna"]
    bpy.ops.mfb.expr_match_joints()                         # an Expression Editor edit: it writes the head's DNA
    shown = st.armature.name, st.kind
    check("an Expression Editor edit made while a body pose is being edited is saved, and the Pose Editor stays on "
          "that pose", head_arm["mfb_head_dna"] != was and shown == (body_arm.name, "body") and st.editing
          and body_arm.get(rig.PROP_EDITING) == "body", f"the Pose Editor shows {shown}, editing: {st.editing}")
    bpy.ops.mfb.pose_finish()
    held = body_arm.get(rig.PROP_EDITING)
    check("and Finish Editing then lets the body rig run again",
          held is None and not st.editing and rig.update_body(body_arm, force=True),
          f"held: {held}, editing: {st.editing}")
    if held:
        del body_arm[rig.PROP_EDITING]
    st.armature, st.kind = arm, "body"

    # --- the DNA the body was assembled from is gone: what reads it names the file, and writes nothing
    key = pose_ui.ORIGINAL_PROP.format(kind="body")
    first, said = arm[key], []
    arm[key] = str(out / "moved_away" / "body.dna")
    st.selected_only = True
    select("upperarm_l_UERBFSolver")
    st.export_path = str(out / "not_written.dna")
    try:
        for run in (lambda: bpy.ops.mfb.pose_validate(target="MHC"), lambda: bpy.ops.mfb.pose_export(geometry=False)):
            try:
                said.append(f"ran: {run()}")
            except RuntimeError as exc:                     # an operator's ERROR report raises in the background
                said.append(str(exc).strip())
    finally:
        arm[key] = first
        st.selected_only = False
    check("Validate for MetaHuman Creator and a Selected Solver Only export say which file to put back when the DNA "
          "the body was assembled from is gone", all("moved_away" in s and "Traceback" not in s for s in said)
          and not (out / "not_written.dna").exists(), " | ".join(s.splitlines()[-1][:110] for s in said))

    # --- Selected Solver Only: a solver of the original DNA is exported with its edits, but not one whose poses the
    # face's correctives read (taking it out of the original takes them out too)
    st.selected_only = True
    select("upperarm_l_UERBFSolver")
    st.export_path = str(out / "exported_upperarm.dna")
    bpy.ops.mfb.pose_export(geometry=False)
    sel = read_dna(out / "exported_upperarm.dna", geometry=False)
    scale, edited = ({p.name: p.scale for p in d.rbf.poses} for d in (sel, dna()))
    check("export a solver of the original DNA onto it: its edits, the other solvers as they were",
          sorted(s.name for s in sel.rbf.solvers) == sorted(s.name for s in original.rbf.solvers)
          and edited["upperarm_l_back_45"] != 1.0 and "lowerarm_l_bend_70" not in scale
          and abs(scale["upperarm_l_back_45"] - edited["upperarm_l_back_45"]) < 1e-6,
          f"{len(sel.rbf.solvers)} solvers, upperarm_l_back_45 x {scale.get('upperarm_l_back_45')}")
    st.kind = "head"
    face = pose_ui.working_dna(arm, "head")
    read = {int(c) for c in face.behavior.psd_columns}
    neck = next((i for i, s in enumerate(face.rbf.solvers) if read & {
        int(c) for p in s.pose_indices for c in face.rbf_ext.poses[int(p)].output_control_indices}), None)
    (out / "exported_neck.dna").unlink(missing_ok=True)
    why = "no solver of the head has poses its correctives read"
    if neck is not None:
        st.solver_index = neck
        st.export_path = str(out / "exported_neck.dna")
        try:
            why = f"ran: {bpy.ops.mfb.pose_export(geometry=False)}"
        except RuntimeError as exc:                 # an operator's ERROR report raises in the background
            why = str(exc).strip()
    check("export of the head's solver whose poses its correctives read, Selected Solver Only: refused, nothing "
          "written", neck is not None and "Selected Solver Only" in why and "Traceback" not in why
          and not (out / "exported_neck.dna").exists(), why.splitlines()[-1][:200])
    st.selected_only = False
    st.kind = "body"

    # --- Replace Names with nothing to search for
    def names():
        return [s.name for s in dna().rbf.solvers] + [p.name for p in dna().rbf.poses]
    before, file = names(), arm[rig.PROP_BODY_DNA]
    for regex in (False, True):
        st.search, st.replace, st.use_regex = "", "x", regex
        try:
            why = f"ran: {bpy.ops.mfb.pose_find_replace()}"
        except RuntimeError as exc:
            why = str(exc).strip()
        check(f"Replace Names with Search For empty{' (a regex pattern)' if regex else ''} is refused: every name "
              f"and the working copy stay", "Search For" in why and "Traceback" not in why and names() == before
              and arm[rig.PROP_BODY_DNA] == file, f"{why.splitlines()[-1][:90]}; first solver: {names()[0]}")
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")

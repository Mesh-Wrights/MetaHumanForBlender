"""Headless test of the buttons no other suite presses, on the archetype.

blender -b --factory-startup --python tests/blender_operators_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Pose Editor (driver joints, solver settings, deleting a solver and a twist setup, Import from DNA, the log); Batch
Export's list; Load MetaHuman DNA and Toggle Lock in the Expression Editor; Paint Region; Remove Drive; Pose
Controls; Remove Character in Character Blend; Refresh in DNA History and in the character library.
"""
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import arguments, bind, character, check, fresh, op, rig, run, select, shown, temp  # noqa: E402
from mfb.blender import batch_export, body_controls as BC, pose_ui  # noqa: E402
from mfb.groom import grow  # noqa: E402

(arch, out), only = arguments(2)
ctx = bpy.context
HEAD, BODY = str(Path(arch) / "SKM_Face.dna"), str(Path(arch) / "SKM_Body.dna")


def saved() -> Path:
    fresh()
    folder = temp(out)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "t.blend"))
    return folder


def pose_editor(arm):
    st = ctx.scene.mfb_pose
    st.armature, st.kind = arm, "body"
    done, why = op("pose_unpack")
    check("the Pose Editor reads the body's solvers", done and len(st.solvers) > 0, why)
    return st


def pick_bones(arm, *names):
    select(arm)
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.select = pb.name in names
    arm.data.bones.active = arm.data.bones[names[0]]


def pose_editor_buttons():
    saved()
    arm = character(arch, "P", head=False)["body"]
    st = pose_editor(arm)

    def solver():
        return pose_ui.working_dna(arm, "body").rbf.solvers[st.solver_index]
    n = len(st.solvers)
    pick_bones(arm, "clavicle_l")
    st.new_name = "Test_UERBFSolver"
    done, why = op("pose_new_solver")
    check("New Solver", done and len(st.solvers) == n + 1, why)
    pick_bones(arm, "thigh_l")
    done, why = op("pose_driver", add=True)
    names = [d.name for d in st.drivers]
    check("Driver Joints adds the selected bone", done and any("thigh_l" in x for x in names)
          and len(solver().raw_control_indices) == 8, why or names)
    done, why = op("pose_driver", add=False)
    names = [d.name for d in st.drivers]
    check("and takes it out again", done and not any("thigh_l" in x for x in names)
          and len(solver().raw_control_indices) == 4, why or names)
    st.radius, st.weight_threshold, st.automatic_radius, st.normalize_method = 33.0, 0.25, True, "1"
    done, why = op("pose_settings")
    s = solver()
    check("Apply Settings stores them in the DNA", done and abs(s.radius - 33) < 1e-4
          and abs(s.weight_threshold - 0.25) < 1e-6 and s.automatic_radius == 0 and s.normalize_method == 1, why)
    done, why = op("pose_delete_solver")
    left = [x.name for x in pose_ui.working_dna(arm, "body").rbf.solvers]
    check("Delete Solver", done and len(st.solvers) == n and "Test_UERBFSolver" not in left, why)
    twists = len(st.twists)
    st.twists_index = twists - 1
    done, why = op("twist_delete")
    check("Delete Setup takes the last twist or swing setup out", twists > 0 and done and len(st.twists) == twists - 1,
          why or twists)
    st.log_index = len(st.log) - 1
    text = st.log[st.log_index].text
    done, why = op("pose_log", action="COPY")
    check("Copy Selected Message runs", done and bool(text), why)
    done, why = op("pose_log", action="CLEAR")
    check("Clear empties the log", done and len(st.log) == 0, why)


def pose_editor_import():
    for path, kind in ((BODY, "body"), (HEAD, "head")):
        for geometry in (True, False):
            saved()
            done, why = op("pose_import", filepath=path, geometry=geometry)
            st = ctx.scene.mfb_pose
            meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.parent == st.armature]
            check(f"Import from DNA: the {kind}, {'with' if geometry else 'without'} geometry", done
                  and st.kind == kind and st.armature is not None and bool(meshes) == geometry,
                  why or f"{len(meshes)} meshes")


def batch_list():
    folder = saved()
    st = batch_export.settings(ctx)
    st.files.clear()
    for name in ("a.blend", "B.blend", "note.txt"):
        (folder / name).write_bytes(b"BLENDER")
    done, why = op("batch_add_files", directory=str(folder), files=[{"name": "a.blend"}, {"name": "note.txt"}])
    check("Add Files takes .blend files only", done and [f.name for f in st.files] == ["a.blend"], why)
    done, why = op("batch_add_folder", directory=str(folder))
    names = [f.name for f in st.files]
    check("Add Folder adds the rest, none twice", done and names == ["a.blend", "B.blend", "t.blend"], why or names)
    st.index = 1
    done, why = op("batch_remove")
    check("Remove File takes the selected one out and leaves it on disk", done and (folder / "B.blend").exists()
          and [f.name for f in st.files] == ["a.blend", "t.blend"] and st.index == 1, why)
    st.index = 1
    op("batch_remove")
    check("after the last row is removed the one before is selected", st.index == 0 and len(st.files) == 1)
    done, why = op("batch_clear")
    check("Clear List", done and len(st.files) == 0 and (folder / "a.blend").exists(), why)
    done, why = op("batch_clear")
    check("an empty list has nothing to clear", not done)
    empty = folder / "empty"
    empty.mkdir()
    done, why = op("batch_add_folder", directory=str(empty))
    check("a folder without a .blend file adds nothing", not done and len(st.files) == 0)


def expression_editor():
    saved()
    done, why = op("expr_load", head=BODY)
    check("Load MetaHuman DNA refuses a body DNA as the head, building nothing", not done and "head DNA" in why
          and not any(o.type == "ARMATURE" for o in bpy.data.objects), why)
    done, why = op("expr_load", head=HEAD, body=BODY)
    st = ctx.scene.mfb_expr
    check("it builds the character and lists its expressions", done and st.armature is not None
          and len(st.expressions) > 50, why or len(st.expressions))
    st.expr_index = 3
    op("expr_lock")
    locked = [e.name for e in st.expressions if e.locked]
    op("expr_lock")
    check("Toggle Lock locks the selected expression, and unlocks it", locked == [st.expressions[3].name]
          and not any(e.locked for e in st.expressions), locked)


def paint_region():
    saved()
    arm = character(arch, "R")["body"]
    st = ctx.scene.mfb_grow
    st.armature, st.style = arm, "BROWS_SHORT"
    head = bind.character_mesh(arm, "head")
    name = grow.group_name(grow._region_of(ctx))
    done, why = op("groom_region_paint")
    group = head.vertex_groups.get(name)
    check("Paint Region opens Weight Paint on the head with the region's group", done and group is not None
          and ctx.mode == "PAINT_WEIGHT" and ctx.object == head and head.vertex_groups.active == group, why or ctx.mode)
    painted = sum(1 for v in head.data.vertices for g in v.groups if g.group == group.index and g.weight > 0)
    check("made from the ready-made outline", painted > 10, painted)
    bpy.ops.object.mode_set(mode="OBJECT")


def remove_drive():
    saved()
    arm = character(arch, "E")["body"]
    op("add_extra_bones", armature=arm.name, preset="EARS")
    names = rig.runtime(arm, "head").dna.definition.raw_control_names
    expression = next(n.rpartition(".")[2] for n in names if "browDown" in n and n.endswith("L"))
    op("drive_extra_bone", armature=arm.name, bone="ear_01_l", expression=expression, axis="0", degrees=40)

    def drivers():
        return [d for d in arm.animation_data.drivers if "ear_01_l" in d.data_path] if arm.animation_data else []
    check("the ear has a drive", len(drivers()) == 1)
    done, why = op("undrive_extra_bone", armature=arm.name, bone="ear_01_l", axis=0)
    check("Remove Drive takes it off", done and not drivers(), why)
    done, why = op("undrive_extra_bone", armature=arm.name, bone="ear_01_l", axis=0)
    check("and says so when there is none", not done and "No drive" in why, why)


def pose_controls():
    saved()
    arm = character(arch, "M", head=False)["body"]
    select(arm)
    done, why = op("body_controls_pose", armature=arm.name)
    check("Pose Controls without controls says so", not done and "Body Animation Controls" in why, why)
    op("body_controls_add", armature=arm.name)
    controls = BC.controls_of(arm)
    select(arm)
    done, why = op("body_controls_pose", armature=arm.name)
    check("it selects the controls, in Pose Mode", done and ctx.object == controls and ctx.mode == "POSE", why)
    bpy.ops.object.mode_set(mode="OBJECT")
    controls.hide_set(True)
    select(arm)
    done, why = op("body_controls_pose", armature=arm.name)
    check("hidden controls are named", not done and "hidden" in why, why)


def blend_list():
    saved()
    st = ctx.scene.mfb_blend
    a, b = st.others.add(), st.others.add()
    a.name, b.name = "one", "two"
    done, why = op("blend_remove", index=0)
    check("Remove Character takes that one out of the blend", done and [x.name for x in st.others] == ["two"], why)
    op("blend_remove", index=5)
    check("an index that isn't there changes nothing", len(st.others) == 1)


def refresh_lists():
    folder = saved()
    arm = character(arch, "H", head=False)["body"]
    st = ctx.scene.mfb_history
    st.armature = arm
    done, why = op("history_save", note="one")
    st.versions.clear()
    done, why = op("history_refresh")
    check("DNA History's Refresh reads the versions from the folder", done and [v.note for v in st.versions] == ["one"],
          why)
    library = folder / "MetaHumans"
    library.mkdir()
    s = ctx.scene.mfb_assembler
    s.library = str(library)
    done, why = op("refresh_library")
    check("Refresh Characters on an empty folder finds none", done, why)
    for name in ("Ada", "Bo"):
        (library / name).mkdir()
        shutil.copy(BODY, library / name / "body.dna")
        shutil.copy(HEAD, library / name / "head.dna")
    done, why = op("refresh_library")
    check("and finds the characters put there since, the first one picked", done and "Ada" in s.character
          and "Ada" in s.head_dna, why or s.character)
    s.name = "Ada, older"
    (library / "Aaron").mkdir()
    shutil.copy(BODY, library / "Aaron" / "body.dna")
    done, why = op("refresh_library")
    check("one added above it doesn't take its place, nor the name typed", done and s.character.endswith("Ada")
          and "Ada" in s.head_dna and s.name == "Ada, older", why or s.character)
    for name in ("Aaron", "Ada", "Bo"):              # nothing of Epic's stays behind
        shutil.rmtree(library / name)


run((pose_editor_buttons, pose_editor_import, batch_list, expression_editor, paint_region, remove_drive,
     pose_controls, blend_list, refresh_lists), only)

"""Headless test of DNA History, Edit Layers, Hand Shape and Expression Transfer over each other.

blender -b --factory-startup --python tests/blender_dna_fixes_test.py -- <template.dna> <ArchetypeDNA folder>
    <out_dir> [case ...]

Restoring a version gives everything that belongs to it back: the edit layers, the hand sliders, the extra bones on
the joints, and it is refused while the Body Animation Controls hold the body; a body never edited isn't marked as
edited; removing a transfer's layer takes its joint movement out too; Mirror works on the last pose of the DNA.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import MIO, arguments, bind, character, check, fresh, op, rig, run, select, temp  # noqa: E402
from mfb.blender import (body_controls as BC, dna_history, expression_transfer as XT,  # noqa: E402
                         expression_ui as XU, keep_edits_ui as KE, pose_ui)
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import dna_edit as E, expression as X  # noqa: E402

(template, arch, out), only = arguments(3)
ctx = bpy.context


def start() -> None:
    fresh()
    bpy.ops.wm.save_as_mainfile(filepath=str(temp(out) / "t.blend"))


def face(name):
    return assemble(AssembleOptions(head_dna=template, name=name, materials=False))["armatures"]["head"]


def body():
    arm = character(arch, "B", head=False, lods={0, 1})["body"]
    ctx.view_layer.objects.active = arm
    ctx.scene.mfb_body.armature = arm
    return arm


def expressions(arm):
    st = ctx.scene.mfb_expr
    ctx.view_layer.objects.active = arm
    st.armature = arm
    op("expr_refresh")
    st.mode, st.propagation, st.strength = "EXPRESSION", "KEEP", 1.0
    return st


def control(arm, name="jawOpen") -> int:
    graph = X.expression_graph(pose_ui.working_dna(arm, "head"))
    return next(c for c, e in graph.items() if e.name == name)


def shape(arm, name="jawOpen") -> np.ndarray:
    dna = pose_ui.working_dna(arm, "head")
    mesh = int(XU._head_mesh(arm)["mfb_mesh_index"])
    return X.target_delta(dna, mesh, X.channels_for(dna, control(arm, name))[0]).copy()


def joints(arm) -> dict:
    column = E.joint_column(pose_ui.working_dna(arm, "head"), control(arm))
    return {j: np.asarray(v).copy() for j, v in column.items()}


def apart(a: dict, b: dict) -> float:
    return max(np.abs(a.get(j, 0) - b.get(j, 0)).max() for j in set(a) | set(b))


def sculpt(st, name="jawOpen", mm=-3.0) -> None:
    """Push the chin of an expression's sculpt and apply it."""
    st.expr_index = [e.name for e in st.expressions].index(name)
    op("expr_sculpt")
    copy = next(o for o in ctx.scene.objects if "mfb_sculpt_for" in o)
    points = MIO.positions(copy.data)
    points[points[:, 2] < np.percentile(points[:, 2], 25), 1] += mm / 1000
    copy.data.vertices.foreach_set("co", points.ravel())
    copy.data.update()
    done, why = op("expr_apply_sculpt")
    check(f"a sculpt of {name} is applied", done, why)
    for o in [o for o in ctx.scene.objects if "mfb_sculpt_for" in o]:
        bpy.data.objects.remove(o)


def save(arm) -> None:
    ctx.scene.mfb_history.armature = arm
    dna_history.refresh(ctx)
    done, why = op("history_save", note="start")
    check("a version is saved", done, why)


def restore(arm) -> tuple[bool, str]:
    st = ctx.scene.mfb_history
    st.armature = arm
    dna_history.refresh(ctx)
    st.index = next(i for i, v in enumerate(st.versions) if v.note == "start")
    return op("history_restore", save_first=False)


def basis(arm) -> np.ndarray:
    return XU._basis_coords(bind.character_mesh(arm, "body")).copy()


def widen(arm) -> None:
    """Move the arms out with Body Shape, joints and all."""
    mesh = bind.character_mesh(arm, "body")
    points = XU._basis_coords(mesh).copy()
    points[:, 0] *= 1.1
    XU._set_basis(mesh, points)
    ctx.scene.mfb_body.match_joints = True
    done, why = op("body_apply")
    check("the body is widened", done, why)


def restore_and_layers():
    start()
    arm = face("L")
    st = expressions(arm)
    save(arm)
    before = shape(arm)
    sculpt(st)
    changed = np.abs(shape(arm) - before).max()
    check("the sculpt is a layer", changed > 0.05 and len(arm.mfb_layers) > 0, [x.name for x in arm.mfb_layers])
    done, why = restore(arm)
    check("the version is restored", done and np.abs(shape(arm) - before).max() < 1e-3, why)
    while len(arm.mfb_layers):
        arm.mfb_layer_index = 0
        st.armature = arm
        if not op("layers_delete")[0]:
            break
    check("no layer left behind takes the sculpt out a second time", np.abs(shape(arm) - before).max() < 1e-3,
          f"{np.abs(shape(arm) - before).max():.4f} cm")


def restore_and_hand_sliders():
    start()
    arm = body()
    sliders, before = arm.mfb_hand_shape, basis(arm)
    save(arm)
    sliders.left.finger_length = 1.3
    op("body_apply")
    grown = np.linalg.norm(basis(arm) - before, axis=1).max() * 100
    done, why = restore(arm)
    left = np.linalg.norm(basis(arm) - before, axis=1).max() * 100
    check("the hand from before the longer fingers is back", done and grown > 0.5 and left < 0.01,
          f"{grown:.2f} cm, then {left:.3f} {why}")
    ctx.view_layer.objects.active = arm
    sliders.left.finger_length = 1.1
    sliders.left.finger_length = 1.0
    left = np.linalg.norm(basis(arm) - before, axis=1).max() * 100
    check("and moving a slider away and back leaves it so", left < 0.01, f"{left:.3f} cm")


def restore_and_extra_bones():
    start()
    arm = body()
    save(arm)
    done, why = op("add_extra_bones", armature=arm.name, preset="CUSTOM", chain_name="ring", parent="hand_l")
    bone = next(b.name for b in arm.data.bones if b.get(rig.PROP_EXTRA))
    widen(arm)

    def from_hand():
        return np.array(arm.data.bones[bone].head_local - arm.data.bones["hand_l"].head_local)
    offset, hand = from_hand(), np.array(arm.data.bones["hand_l"].head_local)
    done, why = restore(arm)
    moved = np.linalg.norm(np.array(arm.data.bones["hand_l"].head_local) - hand) * 100
    check("Restore moves an extra bone with the joint it hangs from", done and moved > 0.5
          and np.linalg.norm(from_hand() - offset) < 1e-3, f"the hand moved {moved:.2f} cm {why}")


def restore_under_controls():
    start()
    arm = body()
    save(arm)
    widen(arm)
    select(arm)
    op("body_controls_add", armature=arm.name)
    before = basis(arm)
    done, why = restore(arm)
    check("Restore is refused while the Body Animation Controls hold the joints", not done and "Controls" in why
          and np.abs(basis(arm) - before).max() == 0 and BC.controls_of(arm) is not None, why)


def body_never_edited():
    start()
    arm = character(arch, "K")["head"]
    save(arm)
    st = expressions(arm)
    sculpt(st, "jawOpen" if "jawOpen" in [e.name for e in st.expressions] else st.expressions[0].name)
    done, why = restore(arm)
    check("Restore doesn't mark the body, which was never edited, as edited", done
          and "body" not in KE.edited_kinds(arm), why or list(KE.edited_kinds(arm)))


def transfer_and_its_layer():
    start()
    source = face("A")
    sculpt(expressions(source))
    dna, c = pose_ui.working_dna(source, "head"), control(source)
    E.set_joint_column(dna, c, {j: v * 1.5 for j, v in joints(source).items()})
    pose_ui._write_working_copies([(source, "head")])
    rig.forget(source, "head")
    target = face("T")
    st = expressions(target)
    st.expr_index = [e.name for e in st.expressions].index("jawOpen")
    before, before_shape = joints(target), shape(target)
    ts = XT._ts(ctx)
    ts.source, ts.joints = source, True
    done, why = op("expr_transfer")
    check("an expression with its joints is transferred", done and apart(before, joints(target)) > 0.01, why)
    target.mfb_layer_index = 0
    done, why = op("layers_delete")
    check("removing its layer takes both the shape and the joint movement out", done
          and apart(before, joints(target)) < 1e-4 and np.abs(shape(target) - before_shape).max() < 1e-3,
          f"joints {apart(before, joints(target)):.5f} {why}")


def mirror_the_last_pose():
    start()
    arm = body()
    st = ctx.scene.mfb_pose
    st.armature, st.kind = arm, "body"
    op("pose_unpack")
    dna = pose_ui.working_dna(arm, "body")
    last = len(dna.rbf.poses) - 1
    st.solver_index = next(i for i, s in enumerate(dna.rbf.solvers) if last in list(s.pose_indices))
    st.pose_index = next(i for i, p in enumerate(st.poses) if p.name == dna.rbf.poses[last].name)
    done, why = op("pose_mirror")
    check("Mirror works on the last pose of the DNA", done, f"{dna.rbf.poses[last].name} {why}")


def skin_weights_on_extra_bones():
    start()
    arm = character(arch, "E")["head"]
    op("add_extra_bones", armature=arm.name, preset="EARS")
    head = XU._head_mesh(arm)
    mesh = int(head["mfb_mesh_index"])
    stored = pose_ui.working_dna(arm, "head").meshes[mesh]
    before = dict(zip(stored.skin_joints[3].tolist(), stored.skin_weights[3].tolist()))
    ear = head.vertex_groups.get("ear_01_l") or head.vertex_groups.new(name="ear_01_l")
    for group in head.vertex_groups:
        group.remove([0, 3])
    ear.add([0], 1.0, "REPLACE")
    expressions(arm)
    done, why = op("expr_apply_skin")
    dna = pose_ui.working_dna(arm, "head")
    skin = dna.meshes[mesh]
    names = [dna.definition.joint_names[j] for j in skin.skin_joints[0]]
    parent = arm.data.bones["ear_01_l"].parent.name
    check("Apply Skin Weights gives an extra bone's weight to the joint it hangs from", done and names == [parent]
          and abs(skin.skin_weights[0].sum() - 1) < 1e-5, why or names)
    after = dict(zip(skin.skin_joints[3].tolist(), skin.skin_weights[3].tolist()))
    check("a vertex with no weight at all keeps the DNA's", set(after) == set(before)
          and all(abs(after[j] - w) < 1e-4 for j, w in before.items()), after)
    check("no vertex is left without a joint", min(len(j) for j in skin.skin_joints) > 0)


def contact_sheet_and_render_settings():
    start()
    arm = character(arch, "S", body=False)["head"]
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    ctx.scene.collection.objects.link(camera)
    camera.location, camera.rotation_euler = (0, -0.6, 1.5), (1.5708, 0, 0)
    ctx.scene.camera = camera
    expressions(arm)
    op("expr_bookmark", action="ADD")
    st = ctx.scene.mfb_contact_sheet
    st.source, st.tile_size = "BOOKMARKS", st.bl_rna.properties["tile_size"].hard_min
    im = ctx.scene.render.image_settings
    im.file_format, im.color_mode, im.color_depth = "OPEN_EXR", "RGBA", "32"
    before = (im.file_format, im.color_mode, im.color_depth)
    done, why = op("expr_contact_sheet")
    check("a contact sheet gives the scene's 32-bit EXR output settings back", done
          and (im.file_format, im.color_mode, im.color_depth) == before,
          why or (im.file_format, im.color_mode, im.color_depth))


run((restore_and_layers, restore_and_hand_sliders, restore_and_extra_bones, restore_under_controls,
     body_never_edited, transfer_and_its_layer, mirror_the_last_pose, skin_weights_on_extra_bones,
     contact_sheet_and_render_settings), only)

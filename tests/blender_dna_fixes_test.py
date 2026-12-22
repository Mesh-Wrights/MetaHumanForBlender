"""Headless test of DNA History, Edit Layers, Hand Shape and Expression Transfer over each other.

blender -b --factory-startup --python tests/blender_dna_fixes_test.py -- <template.dna> <ArchetypeDNA folder>
    <out_dir> [case ...]

Restoring a version gives everything that belongs to it back: the edit layers, the hand sliders, the extra bones on
the joints, and it is refused while the Body Animation Controls hold the body; a body never edited isn't marked as
edited; removing a transfer's layer takes its joint movement out too; Mirror works on the last pose of the DNA; a
vertex without joint weights gets the movement asked of it. A shape key belongs to one expression, whatever number
its shape has in the version.
"""
import json
import os
import stat
import sys
from pathlib import Path
from unittest import mock

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import MIO, arguments, bind, character, check, fresh, op, rig, run, select, temp  # noqa: E402
from mfb.blender import (body_controls as BC, dna_history, edit_layers as L, expression_transfer as XT,  # noqa: E402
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
    channels = X.channels_for(dna, control(arm, name))
    return X.target_delta(dna, mesh, channels[0] if channels else -1).copy()


def with_correctives(arm, name="jawOpen") -> list:
    """The shapes of an expression and of the correctives built on it."""
    dna = pose_ui.working_dna(arm, "head")
    mesh, graph = int(XU._head_mesh(arm)["mfb_mesh_index"]), X.expression_graph(dna)
    c = control(arm, name)
    return [X.target_delta(dna, mesh, ch) for k in (c, *X.downstream(graph, c)) for ch in X.channels_for(dna, k)]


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


def save(arm, note="start") -> None:
    ctx.scene.mfb_history.armature = arm
    dna_history.refresh(ctx)
    done, why = op("history_save", note=note)
    check("a version is saved", done, why)


def forget_layers(arm, note, **changes) -> None:
    """Make a version one of an older add-on, which didn't save the edit layers with it."""
    v = next(v for v in dna_history.versions(dna_history.character(arm)) if v.note == note)
    path = v.path / "version.json"
    os.chmod(path, stat.S_IWRITE)
    data = {**json.loads(path.read_text(encoding="utf-8")), **changes}
    del data["layers"]
    path.write_text(json.dumps(data), encoding="utf-8")


def listed(arm) -> list:
    return [(la.name, la.use, round(la.strength, 3), round(la.applied, 3)) for la in arm.mfb_layers]


def off(a, b) -> float:
    return float(np.abs(a - b).max())


def remove_layer(arm, name) -> None:
    arm.mfb_layer_index = [la.name for la in arm.mfb_layers].index(name)
    done, why = op("layers_delete")
    check(f"the layer {name} is removed", done, why)


def restore(arm, note="start") -> tuple[bool, str]:
    st = ctx.scene.mfb_history
    st.armature = arm
    dna_history.refresh(ctx)
    st.index = next(i for i, v in enumerate(st.versions) if v.note == note)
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


def restore_a_removed_layer():
    start()
    arm = face("L")
    st = expressions(arm)
    jaw0, brow0, all0 = shape(arm), shape(arm, "browDownL"), with_correctives(arm)
    sculpt(st)
    jaw1 = shape(arm)
    save(arm)
    arm.mfb_layers[0].strength = 0.5
    op("layers_apply")
    sculpt(st, "browDownL", -2.0)
    brow1 = shape(arm, "browDownL")
    save(arm, "later")
    remove_layer(arm, "jawOpen")
    done, why = restore(arm)
    check("Restore brings back a layer removed since, as it was, and switches off the one made since", done
          and listed(arm) == [("jawOpen", True, 1.0, 1.0), ("browDownL", False, 1.0, 0.0)], why or listed(arm))
    check("... and says so", "1 edit layer is back" in ctx.scene.mfb_history.status
          and "1 edit layer it doesn't have is off now" in ctx.scene.mfb_history.status, ctx.scene.mfb_history.status)
    check("... the face the version's", off(shape(arm), jaw1) < 1e-4 and off(shape(arm, "browDownL"), brow0) < 1e-4)
    arm.mfb_layers[1].use = True
    op("layers_apply")
    check("the layer made since can be put back", off(shape(arm, "browDownL"), brow1) < 1e-4)
    remove_layer(arm, "jawOpen")
    left = max(off(a, b) for a, b in zip(with_correctives(arm), all0))
    check("removing the layer that came back gives the expression and its correctives from before its sculpt",
          left < 1e-4 and len(all0) > 5, left)
    done, why = restore(arm, "later")
    check("the later version has its layers, at the strength they had", done
          and listed(arm) == [("jawOpen", True, 0.5, 0.5), ("browDownL", True, 1.0, 1.0)], why or listed(arm))
    remove_layer(arm, "jawOpen")
    check("... and its layer comes out whole", off(shape(arm), jaw0) < 1e-4, off(shape(arm), jaw0))

    first = arm.mfb_layers[0]
    first.uid = ""
    uid, first.uid = L._uid(first), ""
    check("a layer of an older add-on is known by what it adds, also after an undo", uid and L._uid(first) == uid)
    # it fails while the list is given back: nothing changed
    was, path, texts, jaw = listed(arm), arm["mfb_head_dna"], len(bpy.data.texts), shape(arm)
    with mock.patch.object(L, "_put", side_effect=RuntimeError("staged failure")):
        done, why = restore(arm)
    check("a failure in the layers gives everything back", not done and "staged failure" in why and listed(arm) == was
          and arm["mfb_head_dna"] == path and len(bpy.data.texts) == texts and off(shape(arm), jaw) == 0
          and off(L.entries(arm.mfb_layers[0])[0]["d"], 0) > 0, why)


def restore_and_merged_layers():
    start()
    arm = face("L")
    st = expressions(arm)
    jaw0, brow0 = shape(arm), shape(arm, "browDownL")
    sculpt(st)
    save(arm, "jaw")
    jaw1 = shape(arm)
    sculpt(st, "browDownL", -2.0)
    save(arm, "both")
    arm.mfb_layer_index = 0
    op("layers_merge")
    save(arm, "merged")
    check("the two layers are merged", len(arm.mfb_layers) == 1, listed(arm))
    done, why = restore(arm, "both")
    check("Restore gives the layers from before the merge, not the merged one with them", done
          and [x[0] for x in listed(arm)] == ["jawOpen", "browDownL"] and all(x[3] == 1 for x in listed(arm)),
          why or listed(arm))
    done, why = restore(arm, "merged")
    check("... and the merged one, not the ones in it", done
          and listed(arm) == [("jawOpen + browDownL", True, 1.0, 1.0)], why or listed(arm))
    done, why = restore(arm, "jaw")
    check("a version with one of the two: the rest of the merge is a layer, off", done
          and listed(arm) == [("jawOpen", True, 1.0, 1.0), ("jawOpen + browDownL without jawOpen", False, 1.0, 0.0)],
          why or listed(arm))
    arm.mfb_layers[1].use = True
    op("layers_apply")
    check("... that adds the brow and leaves the jaw", off(shape(arm), jaw1) < 1e-4
          and off(shape(arm, "browDownL"), brow0) > 0.05)
    for name in [x[0] for x in listed(arm)]:
        remove_layer(arm, name)
    check("removing them all gives the face from before the sculpts", off(shape(arm), jaw0) < 1e-4
          and off(shape(arm, "browDownL"), brow0) < 1e-4)


def restore_an_older_version():
    """A version saved before the layers were saved with it."""
    start()
    arm = face("L")
    st = expressions(arm)
    jaw0 = shape(arm)
    save(arm, "none")
    forget_layers(arm, "none")
    sculpt(st)
    jaw1 = shape(arm)
    done, why = restore(arm, "none")
    check("a version without a list: no layer is left as applied",
          done and listed(arm) == [("jawOpen", False, 1.0, 0.0)],
          why or listed(arm))
    arm.mfb_layers[0].use = True
    op("layers_apply")
    save(arm, "jaw")
    forget_layers(arm, "jaw", time="2999-01-01 00:00:00")           # the layer is from before it
    sculpt(st, "browDownL", -2.0)
    arm.mfb_layers[1].date = "3000-01-01 00:00"
    done, why = restore(arm, "jaw")
    check("... one it holds as it is now stays on, one made since is off", done
          and listed(arm) == [("jawOpen", True, 1.0, 1.0), ("browDownL", False, 1.0, 0.0)], why or listed(arm))
    remove_layer(arm, "jawOpen")
    check("... and comes out whole", off(shape(arm), jaw0) < 1e-4, off(shape(arm), jaw0))
    done, why = restore(arm, "jaw")
    check("... one removed since can't come back, the face has its sculpt", done and off(shape(arm), jaw1) < 1e-4
          and [x[0] for x in listed(arm)] == ["browDownL"], why or listed(arm))
    sculpt(st, "jawOpen", -1.0)
    arm.mfb_layers[-1].strength = 0.5
    op("layers_apply")
    save(arm, "half")
    forget_layers(arm, "half", time="2999-01-02 00:00:00")
    arm.mfb_layers[-1].strength = 1.0
    op("layers_apply")
    done, why = restore(arm, "half")
    check("one whose strength in it isn't known leaves the list, and the status says so", done
          and "jawOpen" not in [x[0] for x in listed(arm)] and "left the list" in ctx.scene.mfb_history.status,
          why or (listed(arm), ctx.scene.mfb_history.status))


def restore_and_new_shapes():
    """Two expressions without a shape get the same number for theirs in two histories of one head."""
    start()
    arm = face("N")
    st = expressions(arm)
    left, right = "eyeLidPressL", "eyeLidPressR"
    head = XU._head_mesh(arm)
    mesh = int(head["mfb_mesh_index"])

    def keys_as_dna() -> str:
        """What is wrong between the head's shape keys and its DNA's shapes, or ""."""
        dna = pose_ui.working_dna(arm, "head")
        names, blocks = dna.definition.blend_shape_channel_names, head.data.shape_keys.key_blocks
        space = XU._space(arm, dna)
        of = {ch: n for n, ch in head["mfb_shape_channels"].items()}
        for name in (left, right):
            if name not in names:
                if name in blocks:
                    return f"a key {name} for no shape"
                continue
            ch = names.index(name)
            if of.get(ch) != name:
                return f"the shape {name} has the key {of.get(ch)}"
            moved = XU._to_dna(space, MIO.key_positions(blocks[name]) - MIO.key_positions(blocks[0]))
            if off(moved, X.target_delta(dna, mesh, ch)) > 1e-3:
                return f"the key {name} isn't its shape"
        return "" if len(of) == len(head["mfb_shape_channels"]) else "two keys for one shape"

    save(arm)
    sculpt(st, left)
    lid = shape(arm, left)
    save(arm, "left")
    restore(arm)
    check("the shape and its key are gone again", left not in head.data.shape_keys.key_blocks and off(lid, 0) > 0.05)
    arm.mfb_layers[0].use = True
    done, why = op("layers_apply")
    check("the layer of an expression that had no shape can be put back", done and off(shape(arm, left), lid) < 1e-4
          and not keys_as_dna(), why or keys_as_dna() or ctx.scene.mfb_expr.status)
    restore(arm)
    sculpt(st, right, 2.0)
    check("the other expression's shape has its key", not keys_as_dna(), keys_as_dna())
    save(arm, "right")
    done, why = restore(arm, "left")
    check("Restore: a shape key is the expression's it is named after",
          done and not keys_as_dna(), why or keys_as_dna())
    sculpt(st, right, 2.0)
    check("... and so is one sculpted after", off(shape(arm, right), 0) > 0.05 and not keys_as_dna(), keys_as_dna())
    done, why = restore(arm, "right")
    check("a shape under another number in the version keeps its key", done and not keys_as_dna(), why or keys_as_dna())


def no_joint_weights():
    """A vertex whose joint weights are all gone, in the DNA and on the mesh."""
    start()
    arm = face("W")
    st = expressions(arm)
    head = XU._head_mesh(arm)
    dna = pose_ui.working_dna(arm, "head")
    mesh = int(head["mfb_mesh_index"])
    v = int(np.linalg.norm(shape(arm, "mouthCornerPullL"), axis=1).argmax())
    other = int(XU._mirror_table(dna, mesh)[v])
    for i in (v, other):
        dna.meshes[mesh].skin_weights[i] = np.zeros(0, np.float32)
        dna.meshes[mesh].skin_joints[i] = np.zeros(0, np.uint16)
    for group in head.vertex_groups:
        group.remove([v, other])
    pose_ui._write_working_copies([(arm, "head")])
    rig.forget(arm, "head")
    before = shape(arm, "mouthCornerPullL")[v]
    st.expr_index = [e.name for e in st.expressions].index("mouthCornerPullL")
    op("expr_sculpt")
    copy = next(o for o in ctx.scene.objects if "mfb_sculpt_for" in o)
    copy.data.vertices[v].co.y -= 0.002
    done, why = op("expr_apply_sculpt")
    now = shape(arm, "mouthCornerPullL")[v]
    check("Apply Sculpt moves a vertex without joint weights by what was sculpted, 2 mm", done
          and abs(np.linalg.norm(now - before) - 0.2) < 1e-3, why or np.linalg.norm(now - before))
    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    done, why = op("expr_mirror")
    there = shape(arm, "mouthCornerPullR")[other]
    check("Mirror moves its partner as far", done and abs(np.linalg.norm(there) - np.linalg.norm(now)) < 1e-3
          and other != v, why or (np.linalg.norm(there), np.linalg.norm(now)))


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


def restore_fails_with_a_chain():
    start()
    arm = body()
    op("add_extra_bones", armature=arm.name, preset="CUSTOM", chain_name="ring", parent="hand_l", count=3)
    save(arm)

    def chain():
        return {b.name: np.append(np.array(b.matrix_local).ravel(), b.length) for b in arm.data.bones
                if b.get(rig.PROP_EXTRA)}
    first = chain()
    widen(arm)
    wide = chain()
    with mock.patch.object(dna_history, "_restore_layers", side_effect=RuntimeError("staged failure")):
        done, why = restore(arm)
    check("a restore that fails gives a chain of extra bones back as it was", not done and "staged" in why
          and len(wide) == 3 and max(off(wide[n], b) for n, b in chain().items()) < 1e-5,
          max(off(wide[n], b) for n, b in chain().items()))
    done, why = restore(arm)
    check("one that goes through puts the whole chain where it was", done
          and max(off(first[n], b) for n, b in chain().items()) < 1e-4 < off(first["ring_01"], wide["ring_01"]), why)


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


run((restore_and_layers, restore_a_removed_layer, restore_and_merged_layers, restore_an_older_version,
     restore_and_new_shapes, no_joint_weights, restore_and_hand_sliders, restore_and_extra_bones,
     restore_fails_with_a_chain, restore_under_controls, body_never_edited, transfer_and_its_layer,
     mirror_the_last_pose, skin_weights_on_extra_bones, contact_sheet_and_render_settings), only)

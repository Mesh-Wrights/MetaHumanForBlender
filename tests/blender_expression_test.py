"""Headless test of the Expression Editor.

blender -b --factory-startup --python tests/blender_expression_test.py -- <head_with_blendshapes.dna> <out_dir>
"""
import json
import shutil
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import dna_edit as E, expression as X, normals as N, wrap as W  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "expr_test.blend"))
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, name="X", materials=False))
arm = res["armatures"]["head"]
st = bpy.context.scene.mfb_expr
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def pick(name):
    st.expr_index = [e.name for e in st.expressions].index(name)


def dna():
    return pose_ui.working_dna(arm, "head")


try:
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    n_psd = sum(e.is_psd for e in st.expressions)
    check("expressions listed", len(st.expressions) > 700, f"{len(st.expressions) - n_psd} expressions, {n_psd} correctives")
    head = XU._head_mesh(arm)
    pick("jawOpen"); bpy.ops.mfb.expr_preview()
    check("preview shows the expression", abs(arm.pose.bones["FACIAL_C_Jaw"].rotation_euler.x) > 0.2)

    # --- Preview Selected and Neutral (#33): the operator itself leaves the evaluated head in the new pose, then asks
    # the 3D Viewports to redraw (already evaluated, nothing else would redraw them). The head is read at the redraw
    # request, from a depsgraph taken before, so no later update by Blender or the test can fill it in.
    dg = ctx.evaluated_depsgraph_get()
    seen = []

    def sample():
        ev = head.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.zeros(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        return co

    redraw = XU.ctx.redraw_3d_views
    XU.ctx.redraw_3d_views = lambda *a: seen.append(sample()) or redraw(*a)
    after = []                                    # each operator's pose, once Blender and the test have evaluated it
    try:
        bpy.ops.mfb.expr_neutral()
        after.append(XU._evaluated_coords(ctx, head).ravel())
        pick("eyeBlinkL"); bpy.ops.mfb.expr_preview()
        after.append(XU._evaluated_coords(ctx, head).ravel())
    finally:
        XU.ctx.redraw_3d_views = redraw
    late = [float(np.abs(a - b).max()) for a, b in zip(seen, after)]
    moved = float(np.abs(after[1] - after[0]).max())
    check("Neutral and Preview Selected each ask the 3D Viewports to redraw with the head already in its own pose "
          "(the same as fully evaluated afterwards), and eyeBlinkL moves it",
          len(seen) == 2 and max(late) < 1e-6 and moved > 1e-3,
          f"{len(seen)} requests, off by {late}, eyeBlinkL moves the head by {moved * 1000:.1f} mm")

    # ctx.redraw_3d_views tags every 3D Viewport of every window, and nothing else
    class Area:
        def __init__(self, kind):
            self.type, self.tagged = kind, 0

        def tag_redraw(self):
            self.tagged += 1

    class NS:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    areas = [[Area("VIEW_3D"), Area("PROPERTIES"), Area("VIEW_3D")], [Area("OUTLINER"), Area("VIEW_3D")]]
    wm = NS(windows=[NS(screen=NS(areas=areas[0])), NS(screen=NS(areas=areas[1])), NS(screen=None)])
    count = XU.ctx.redraw_3d_views(wm)
    check("the redraw request tags every 3D Viewport of every window once, and no other area",
          count == 3 and [a.tagged for w in areas for a in w] == [1, 0, 1, 0, 1], f"{count} tagged")

    # --- the Pose Editor holding the head: the face rig doesn't run, so Preview Selected says so instead of nothing
    arm[rig.PROP_EDITING] = "head"
    raw = dict(arm.pose.bones[rig.FACE_ROOT].items())
    pick("jawOpen")
    refused = []
    try:
        for op in (bpy.ops.mfb.expr_preview, bpy.ops.mfb.expr_neutral):
            try:
                refused.append(op() == {"CANCELLED"})
            except RuntimeError as exc:                  # an operator's ERROR report raises in the background
                refused.append("Pose Editor" in str(exc))
    finally:
        del arm[rig.PROP_EDITING]
    refused = refused == [True, True]
    check("Preview Selected and Neutral refuse while the Pose Editor holds the head, raw controls untouched",
          refused and dict(arm.pose.bones[rig.FACE_ROOT].items()) == raw)
    pick("jawOpen"); bpy.ops.mfb.expr_preview()

    # --- a shape key moved in the Shape Keys list keeps its own weight: the rig finds each key's channel again
    def weights():
        return {k.name: round(k.value, 4) for k in head.data.shape_keys.key_blocks if abs(k.value) > 1e-4}

    was, keys = weights(), head.data.shape_keys.key_blocks
    on = next(iter(was))
    for o in ctx.view_layer.objects:
        o.select_set(o == head)
    ctx.view_layer.objects.active = head
    head.active_shape_key_index = keys.find(on)
    bpy.ops.object.shape_key_move(type="DOWN")
    rig.update_rig(arm, force=True)
    now = weights()
    check("after Move Shape Key Down, each shape key of the head keeps its own weight", was and now == was,
          f"{was} -> {now}")
    head.active_shape_key_index = keys.find(on)
    bpy.ops.object.shape_key_move(type="UP")
    rig.update_rig(arm, force=True)
    head.shape_key_add(name="made_by_hand", from_mix=False)
    rig.update_rig(arm, force=True)                         # the rig has seen this many keys
    head.shape_key_add(name="made_by_hand_too", from_mix=False)
    head.active_shape_key_index = len(keys) - 1             # then as many again, but one new at the top and the
    bpy.ops.object.shape_key_move(type="TOP")               # last one gone: every key one place further
    head.shape_key_remove(keys["made_by_hand"])
    rig.update_rig(arm, force=True)
    now = weights()
    check("nor when a key is added and another removed, with as many keys as before", was and now == was,
          f"{was} -> {now}")
    head.shape_key_remove(keys["made_by_hand_too"])
    head.active_shape_key_index = 0
    rig.update_rig(arm, force=True)

    # --- sculpt jawOpen: push the lower face 3 mm forward in the posed shape
    st.mode = "EXPRESSION"
    bpy.ops.mfb.expr_sculpt()
    sculpt = next(o for o in bpy.context.scene.objects if "mfb_sculpt_for" in o)
    co = np.zeros(len(sculpt.data.vertices) * 3, np.float32); sculpt.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    region = co[:, 2] < np.percentile(co[:, 2], 25)
    co[region, 1] -= 0.003
    sculpt.data.vertices.foreach_set("co", co.ravel()); sculpt.data.update()
    graph = X.expression_graph(dna())
    jaw = next(c for c, e in graph.items() if e.name == "jawOpen")
    down = [c for c in X.downstream(graph, jaw)][:3]
    lock = down[0]
    st.expressions[[e.control for e in st.expressions].index(lock)].locked = True
    mi = int(head["mfb_mesh_index"])
    before = {c: X.target_delta(dna(), mi, X.channels_for(dna(), c)[0]).copy() for c in down if X.channels_for(dna(), c)}
    st.propagation, st.strength = "KEEP", 1.0
    bpy.ops.mfb.expr_apply_sculpt()
    bpy.ops.mfb.expr_preview()
    now = XU._evaluated_coords(ctx, head)
    err = np.abs(now - co).max() * 1000
    check("sculpted expression is reproduced by the rig (corrective shape)", err < 0.05, f"max error {err:.3f} mm")
    after = {c: X.target_delta(dna(), mi, X.channels_for(dna(), c)[0]) for c in before}
    changed = [c for c in before if not np.allclose(before[c], after[c])]
    check("propagation changed unlocked correctives, not the locked one",
          lock not in changed and len(changed) == len(before) - (lock in before), f"{len(changed)} changed")
    over = XU._keep_overlaps(arm, jaw, st)
    check("the status says how many combined poses Keep Combinations can't keep",
          (f"can't keep {len(over)} combined poses" in st.status) == bool(over), f"{len(over)}; {st.status}")
    pick("jawOpen")
    bpy.ops.mfb.expr_keep_overlaps()
    text = bpy.data.texts.get("Keep Combinations jawOpen")
    lines = [ln.body for ln in text.lines if " x  " in ln.body] if text else []
    check("List Poses Keep Combinations Can't Keep writes each pose, worst first, with its multiple",
          len(lines) == len(over) and (not over or X.pose_name(graph, over[0][0]) in lines[0]),
          f"{len(lines)} lines; {lines[:1]}")
    mine = bpy.data.texts.new("Keep Combinations browDownL")
    mine.write("notes of my own")
    pick("browDownL")
    bpy.ops.mfb.expr_keep_overlaps()
    bpy.ops.mfb.expr_keep_overlaps()
    check("the list never writes over a text of the user's, and refreshes its own",
          mine.as_string() == "notes of my own" and bpy.data.texts.get("Keep Combinations browDownL.001") is not None
          and bpy.data.texts.get("Keep Combinations browDownL.002") is None)
    coll = bpy.data.collections.new("Scans")
    bpy.context.scene.collection.children.link(coll)
    for n in ("mouthCornerPullL", "SCULPT_jawOpen"):
        coll.objects.link(bpy.data.objects.new(n, bpy.data.meshes.new(n)))
    st.source_collection = coll
    bpy.ops.mfb.expr_keep_overlaps(collection=True)
    report = bpy.data.texts.get("Keep Combinations Scans")
    body = report.as_string() if report else ""
    want = {n: len(XU._keep_overlaps(arm, c, st, locked=set(done)))
            for n, c, done in (("jawOpen", jaw, set()), ("mouthCornerPullL",
                               next(c for c, e in graph.items() if e.name == "mouthCornerPullL"), {jaw}))}
    check("the list for the picked collection gives each expression's poses, in the order it applies them",
          report is not None and body.index("An edit of jawOpen") < body.index("An edit of mouthCornerPullL")
          and all(f"An edit of {n}: {k} poses" in body for n, k in want.items()), str(want))
    for o in list(coll.objects):
        if o.name.startswith("SCULPT_"):
            bpy.data.objects.remove(o)
    bpy.ops.mfb.expr_keep_overlaps(collection=True)
    body = report.as_string()
    check("with one expression left, the collection list still names it", "An edit of mouthCornerPullL: " in body
          and "An edit of jawOpen" not in body)
    coll.objects.link(bpy.data.objects.new("SCULPT_mouthCornerPullL", bpy.data.meshes.new("x")))
    try:
        bpy.ops.mfb.expr_keep_overlaps(collection=True)
        refused = None
    except RuntimeError as exc:
        refused = str(exc)
    check("a collection Apply Collection would refuse (two meshes for one expression) gets no list",
          refused is not None and "Several meshes" in refused and report.as_string() == body, refused or "listed")
    for o in list(coll.objects):
        bpy.data.objects.remove(o)
    coll.objects.link(bpy.data.objects.new("not_an_expression", bpy.data.meshes.new("y")))
    try:
        bpy.ops.mfb.expr_keep_overlaps(collection=True)
        refused = None
    except RuntimeError as exc:
        refused = str(exc)
    check("a collection with nothing to apply gets no list, and says why", refused is not None
          and "can be applied" in refused and "not_an_expression" in refused, refused or "listed")
    st.source_collection = None
    pick("jawOpen")
    bpy.ops.mfb.expr_sculpt()
    pick("browDownL")
    targets = XU._overlap_targets(ctx, arm, XU._panel_graph(arm))
    check("the panel warns for the selected expression and for the one Apply Sculpt would change",
          targets == [XU._current(ctx).control, jaw], str(targets))
    for o in [o for o in bpy.context.scene.objects if "mfb_sculpt_for" in o]:
        bpy.data.objects.remove(o)
    XU._head_mesh(arm).hide_set(False)
    st.propagation = "CARRY"
    check("Carry Into Combinations has no poses it can't keep", XU._keep_overlaps(arm, jaw, st) == [])
    real_path = arm["mfb_head_dna"]
    arm["mfb_head_dna"] = str(out / "moved_away.dna")
    check("the panel reads no DNA file to warn: nothing while the armature points at another file",
          XU._panel_graph(arm) is None and not pose_ui.has_working_dna(arm, "head"))
    arm["mfb_head_dna"] = real_path
    pose_ui.forget_dna(arm, "head")
    check("nor before the working DNA is in memory",
          XU._panel_graph(arm) is None and not pose_ui.has_working_dna(arm, "head"))
    dna()
    st.propagation = "KEEP"

    # --- branch, previews
    pick("jawOpen")
    bpy.ops.mfb.expr_branch(direction="DOWN")
    check("downstream branch marked", sum(e.marked for e in st.expressions) == len(X.downstream(graph, jaw)) + 1)
    bpy.ops.mfb.expr_previews()
    n_prev = len(bpy.data.collections["MFB_Previews"].objects)
    bpy.ops.mfb.expr_delete_previews()
    check("preview sculpt meshes", n_prev == min(24, len(X.downstream(graph, jaw))))

    # --- neutral: raise the whole face 1 mm, joints follow
    bpy.ops.mfb.expr_neutral()
    st.mode = "NEUTRAL"
    basis = head.data.shape_keys.key_blocks[0]
    b = np.zeros(len(basis.data) * 3, np.float32); basis.data.foreach_get("co", b)
    b = b.reshape(-1, 3); b[:, 2] += 0.001
    basis.data.foreach_set("co", b.ravel()); head.data.update()
    root_before = arm.data.bones["FACIAL_C_FacialRoot"].head_local.copy()
    bpy.ops.mfb.expr_apply_neutral()
    moved = (arm.data.bones["FACIAL_C_FacialRoot"].head_local - root_before).z * 1000
    lod1 = dna().meshes[dna().definition.mesh_names.index("head_lod1_mesh")]
    lod1_orig = read_dna(head_path, meshes={dna().definition.mesh_names.index("head_lod1_mesh")})
    lod_shift = (lod1.positions - lod1_orig.meshes[dna().definition.mesh_names.index("head_lod1_mesh")].positions)[:, 1].mean()
    check("neutral reshape stored, joints matched, LODs carried", abs(moved - 1.0) < 0.05 and abs(lod_shift - 0.1) < 0.01,
          f"face root moved {moved:.3f} mm, LOD1 moved {lod_shift * 10:.3f} mm")

    # --- the skin around the eyes raised: what sits on it follows, the eyeballs only with Eyes and Teeth Follow (#102)
    def lod0(d, name):
        return np.array(d.meshes[d.definition.mesh_names.index(f"{name}_lod0_mesh")].positions, float)

    def eye_world(name):
        o = next(o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == f"{name}_lod0_mesh")
        p = XU._world(o, XU._basis_coords(o))
        return (p.min(0) + p.max(0)) / 2

    def lift_eyes():
        """The head's Basis 2 mm up within 18 mm of each eyeball's centre, fading out by 30 mm; then Apply Neutral."""
        p = XU._world(head, XU._basis_coords(head))
        d = np.min([np.linalg.norm(p - eye_world(n), axis=1) for n in ("eyeLeft", "eyeRight")], axis=0)
        t = np.clip((0.030 - d) / 0.012, 0, 1)
        XU._set_basis(head, XU._local(head, p + (t * t * (3 - 2 * t))[:, None] * [0, 0, 0.002]))
        before = XU._dna(arm)
        return before, bpy.ops.mfb.expr_apply_neutral(), XU._dna(arm)

    def followed(before, after, name):
        """How far the mesh moved against the head skin nearest to it (medians, DNA units)."""
        h0 = np.array(before.meshes[mi].positions, float)
        skin = np.linalg.norm(np.array(after.meshes[mi].positions, float) - h0, axis=1)
        tree = __import__("mathutils").kdtree.KDTree(len(h0))
        for i, v in enumerate(h0):
            tree.insert(v, i)
        tree.balance()
        r = lod0(before, name)
        own = np.linalg.norm(lod0(after, name) - r, axis=1)
        return float(np.median(own)), float(np.median([skin[tree.find(v)[1]] for v in r]))

    def eye_joints(d):
        at, names = W.joints_at(d), d.definition.joint_names
        return np.array([at[names.index(j)] for j in ("FACIAL_L_Eye", "FACIAL_R_Eye")])

    def ball_centres(d):
        return np.array([(lambda p: (p.min(0) + p.max(0)) / 2)(lod0(d, n)) for n in ("eyeLeft", "eyeRight")])

    st.match_joints = st.transfer_lods = True
    check("Eyes and Teeth Follow is off by default", not getattr(st, "follow_eyes", True))
    before, done, after = lift_eyes()
    for name in ("eyelashes", "eyeEdge", "eyeshell"):
        own, skin = followed(before, after, name)
        check(f"Apply Neutral: {name} follows the skin under it", done == {"FINISHED"} and skin > 0.1
              and abs(own - skin) < 0.1 * skin, f"moved {own * 10:.3f} mm, the skin under it {skin * 10:.3f} mm")
    balls = max(np.abs(lod0(after, n) - lod0(before, n)).max() for n in ("eyeLeft", "eyeRight"))
    drift = np.linalg.norm(eye_joints(after) - eye_joints(before), axis=1).max()
    check("without Eyes and Teeth Follow, the eyeballs and their joints stay", balls < 1e-6 and drift < 1e-6,
          f"eyeballs {balls * 10:.4f} mm, eye joints {drift * 10:.4f} mm")
    st.follow_eyes = True
    before, done, after = lift_eyes()
    went = np.linalg.norm(ball_centres(after) - ball_centres(before), axis=1)
    off = np.linalg.norm((eye_joints(after) - ball_centres(after)) - (eye_joints(before) - ball_centres(before)), axis=1)
    own, skin = followed(before, after, "eyelashes")
    check("with it, the eyeballs follow the lids, their joints with them", done == {"FINISHED"} and went.min() > 0.05
          and (off < 0.05 * went).all() and abs(own - skin) < 0.1 * skin,
          f"eyeballs moved {went.round(3)}, joints off {off.round(4)} cm; lashes {own:.3f}, skin {skin:.3f} cm")

    def assembled(name):
        return next(o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == f"{name}_lod0_mesh")

    def corner_normals(obj):
        """(Blender's corner normals of the object, those its DNA mesh gives) for the working DNA."""
        d, me = XU._dna(arm), obj.data
        m = d.meshes[int(obj["mfb_mesh_index"])]
        n = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", n)
        return n.reshape(-1, 3), XU._space(arm, d).directions(m.normals[m.layout_normals[np.concatenate(m.faces)]])

    worst = {n: float(N.angles(*corner_normals(assembled(n))).max()) for n in ("eyelashes", "eyeshell", "eyeEdge")}
    check("the parts that followed the lids have the normals their DNA meshes give", max(worst.values()) < 0.1,
          ", ".join(f"{n} up to {a:.3f} degrees off" for n, a in worst.items()))

    # the line between the lips lifted: with Eyes and Teeth Follow the teeth and the joints inside them go with it,
    # the eyes stay
    line = W.Head(XU._dna(arm).meshes[mi]).loops["line"]
    p = XU._world(head, XU._basis_coords(head))
    t = np.clip((0.045 - np.linalg.norm(p - p[line].mean(0), axis=1)) / 0.015, 0, 1)
    XU._set_basis(head, XU._local(head, p + (t * t * (3 - 2 * t))[:, None] * [0, 0, 0.002]))
    before = XU._dna(arm)
    done, after = bpy.ops.mfb.expr_apply_neutral(), XU._dna(arm)
    lips = (np.array(after.meshes[mi].positions, float) - np.array(before.meshes[mi].positions, float))[line].mean(0)
    teeth = (lod0(after, "teeth") - lod0(before, "teeth")).mean(0)
    j = before.definition.joint_names.index("FACIAL_C_TeethUpper")
    upper = W.joints_at(after)[j] - W.joints_at(before)[j]
    balls = np.linalg.norm(ball_centres(after) - ball_centres(before), axis=1).max()
    drift = np.linalg.norm(eye_joints(after) - eye_joints(before), axis=1).max()
    size = np.linalg.norm(lips)
    check("with it, the teeth and FACIAL_C_TeethUpper follow the lips, the eyes stay", done == {"FINISHED"}
          and size > 0.15 and np.linalg.norm(teeth - lips) < 0.1 * size and np.linalg.norm(upper - lips) < 0.1 * size
          and balls < 1e-3 and drift < 1e-3, f"lips {lips.round(3)}, teeth {teeth.round(3)}, FACIAL_C_TeethUpper "
          f"{upper.round(3)} cm; eyeballs {balls:.1e}, eye joints {drift:.1e} cm")
    st.follow_eyes = False

    # --- the lashes edited in Blender only, then the chin sculpted: the edit stays, and the lashes, far from the chin,
    # don't move. Then the lids lifted: the lashes move from where Blender has them, and their DNA mesh gets that
    lashes = assembled("eyelashes")
    edited = XU._world(lashes, XU._basis_coords(lashes))
    edited[::2, 2] -= 0.001                                     # every other vertex 1 mm down
    XU._set_basis(lashes, XU._local(lashes, edited))
    edited = XU._basis_coords(lashes).copy()
    p = XU._world(head, XU._basis_coords(head))
    eye = (eye_world("eyeLeft") + eye_world("eyeRight")) / 2
    front = np.sign(eye[1] - p[:, 1].mean())                    # the way the face looks, along Y
    band = np.flatnonzero((np.abs(p[:, 2] - (eye[2] - 0.11)) < 0.01) & (np.abs(p[:, 0] - eye[0]) < 0.01))
    chin = p[band[np.argmax(front * p[band, 1])]]
    t = np.clip((0.030 - np.linalg.norm(p - chin, axis=1)) / 0.010, 0, 1)
    XU._set_basis(head, XU._local(head, p + (t * t * (3 - 2 * t))[:, None] * [0, 0.002 * front, 0]))
    before = XU._dna(arm)
    done, after = bpy.ops.mfb.expr_apply_neutral(), XU._dna(arm)
    reshaped = np.linalg.norm(np.array(after.meshes[mi].positions) - before.meshes[mi].positions, axis=1).max()
    kept = float(np.abs(XU._basis_coords(lashes) - edited).max())
    same = float(np.abs(lod0(after, "eyelashes") - lod0(before, "eyelashes")).max())
    check("the chin sculpted: an edit of the lashes in Blender stays, and the lashes don't move, there or in the DNA",
          done == {"FINISHED"} and reshaped > 0.15 and kept == 0 and same == 0,
          f"chin moved {reshaped * 10:.2f} mm; lashes {kept * 1000:.4f} mm in Blender, {same * 10:.4f} in the DNA")
    has = XU._world(lashes, XU._basis_coords(lashes))
    before, done, after = lift_eyes()
    move = XU._world(lashes, XU._basis_coords(lashes)) - has
    space = XU._space(arm, after)
    shown = float(np.abs(XU._to_blender(space, lod0(after, "eyelashes")) - XU._basis_coords(lashes)).max())
    check("the lids lifted: the edited lashes go up with them, the edit kept, and their DNA mesh is what Blender shows",
          done == {"FINISHED"} and np.median(move[:, 2]) > 0.001 and np.abs(move[:, :2]).max() < 1e-5
          and shown < 1e-6, f"up {np.median(move[:, 2]) * 1000:.3f} mm (median), across up to "
          f"{np.abs(move[:, :2]).max() * 1000:.4f} mm; the DNA's {shown * 1000:.5f} mm from Blender's")

    # a copy of the lashes under the armature: they stay, with a warning, and the rest is applied. A copy of an eyeball
    # with Eyes and Teeth Follow on refuses, as for the head
    twin = lashes.copy()
    lashes.users_collection[0].objects.link(twin)
    try:
        before, done, after = lift_eyes()
        stayed = float(np.abs(lod0(after, "eyelashes") - lod0(before, "eyelashes")).max())
        edge = float(np.abs(lod0(after, "eyeEdge") - lod0(before, "eyeEdge")).max())
        check("a copy of the lashes: they stay, and Apply Neutral goes on for the rest", done == {"FINISHED"}
              and stayed == 0 and edge > 0.05, f"lashes {stayed * 10:.4f} mm, eye edge {edge * 10:.3f} mm")
    finally:
        bpy.data.objects.remove(twin)
    ball = assembled("eyeLeft")
    twin = ball.copy()
    ball.users_collection[0].objects.link(twin)
    st.follow_eyes = True
    p, why = XU._basis_coords(head).copy(), ""
    try:
        before = XU._dna(arm)
        lift_eyes()
    except RuntimeError as exc:                     # an operator's ERROR report raises in the background
        why = str(exc)
    finally:
        bpy.data.objects.remove(twin)
        st.follow_eyes = False
        XU._set_basis(head, p)
    check("a copy of an eyeball with Eyes and Teeth Follow on: refused, the DNA as it was",
          "2 meshes for eyeLeft_lod0_mesh" in why and XU._dna(arm) is before, why)

    # --- skin weights, copy joints
    st.mode = "SKIN"
    vg = head.vertex_groups[0]
    vg.add([0], 0.25, "ADD")
    bpy.ops.mfb.expr_apply_skin()
    check("skin weights stored", dna().meshes[mi].skin_weights[0].sum() > 0.99)
    st.mode = "JOINTS"
    pick("jawOpen"); st.copy_target = "jawLeft"
    bpy.ops.mfb.expr_copy_joints()
    a = E.joint_column(dna(), jaw)
    b2 = E.joint_column(dna(), next(c for c, e in graph.items() if e.name == "jawLeft"))
    keys = set(a) | set(b2)
    z = np.zeros(9)
    check("copy expression joints", all(np.allclose(a.get(j, z), b2.get(j, z), atol=1e-5) for j in keys),
          f"{len(keys)} joints compared")
    bpy.ops.mfb.expr_match_joints()
    check("run joints matching", "Joints matching" in st.status)

    # --- helpers
    bpy.ops.mfb.expr_bookmark(action="PRESET_EYES")
    n_eyes = len(st.bookmarks)
    bpy.ops.mfb.expr_bookmark(action="PRESET_FULL")
    st.bookmark_index = 0
    bpy.ops.mfb.expr_bookmark(action="APPLY")
    applied = arm.pose.bones[rig.FACE_ROOT][st.bookmarks[0].name]
    bpy.ops.mfb.expr_bookmark_file(export=True, filepath=str(out / "bm.json"))
    st.bookmarks.clear()
    bpy.ops.mfb.expr_bookmark_file(export=False, filepath=str(out / "bm.json"))
    check("bookmarks: presets, apply, export, import", n_eyes > 10 and applied == 1.0 and len(st.bookmarks) > n_eyes)
    bpy.ops.mfb.expr_rom()
    check("range-of-motion keys", bpy.context.scene.frame_end > 400, f"{bpy.context.scene.frame_end} frames")
    st.follow_eyes = True
    bpy.ops.mfb.expr_settings_file(save=True, filepath=str(out / "settings.json"))
    st.propagation, st.follow_eyes = "CARRY", False
    bpy.ops.mfb.expr_settings_file(save=False, filepath=str(out / "settings.json"))
    saved = json.loads((out / "settings.json").read_text())
    check("settings save and load", st.propagation == "KEEP" and st.follow_eyes and saved["locked"])
    del saved["follow_eyes"]
    (out / "settings_old.json").write_text(json.dumps(saved))
    st.follow_eyes = False
    bpy.ops.mfb.expr_settings_file(save=False, filepath=str(out / "settings_old.json"))
    check("a settings file without Eyes and Teeth Follow leaves it as it is", not st.follow_eyes)
    st.file_path = str(out / "edited_head.dna")
    bpy.ops.mfb.expr_save_dna()
    back = read_dna(out / "edited_head.dna", meshes={mi})
    check("save DNA from memory", np.allclose(back.meshes[mi].positions, dna().meshes[mi].positions))
    for up in ("Y", "Z"):
        st.file_path, st.export_up = str(out / f"head_{up}.fbx"), up
        bpy.ops.mfb.expr_export_fbx()
    check("export FBX Y-up and Z-up", (out / "head_Y.fbx").stat().st_size > 1e6 and (out / "head_Z.fbx").exists())

    # --- Range-of-Motion Animation again: the run before it leaves no keys behind
    scene = bpy.context.scene
    st.rom_step = 8
    bpy.ops.mfb.expr_rom()
    st.rom_step = 4
    bpy.ops.mfb.expr_rom()
    ad = arm.animation_data
    path = f'pose.bones["{rig.FACE_ROOT}"]["{{}}"]'.format
    curves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None))
    names = [e.name for c, e in sorted(XU._graph(arm).items()) if not e.is_psd]
    last = max(int(k.co[0]) for fc in curves if fc.data_path.startswith(path("")[:-2]) for k in fc.keyframe_points)
    wrong = {}
    for i in range(12):                         # at its peak each expression plays alone, and none in between
        for frame, want in ((scene.frame_start + 4 * i, []), (scene.frame_start + 4 * i + 2, [names[i]])):
            on = [n for n in names if curves.find(path(n)).evaluate(frame) > 0.01]
            if on != want:
                wrong[frame] = on
    check("Range-of-Motion Animation run again with fewer frames per expression: each expression plays alone, and "
          "no key is left after the last frame", not wrong and last == scene.frame_end,
          f"last key at {last}, the scene ends at {scene.frame_end}; "
          + "; ".join(f"frame {f}: {on}" for f, on in list(wrong.items())[:3]))

    # --- a bookmark list that got shorter than its selected row
    st.bookmarks.clear()
    st.bookmark_name = "one"
    bpy.ops.mfb.expr_bookmark(action="ADD")
    bpy.ops.mfb.expr_settings_file(save=True, filepath=str(out / "settings_one.json"))
    for name in ("two", "three"):
        st.bookmark_name = name
        bpy.ops.mfb.expr_bookmark(action="ADD")
    st.bookmark_index = 2
    bpy.ops.mfb.expr_settings_file(save=False, filepath=str(out / "settings_one.json"))
    try:
        why = f"{bpy.ops.mfb.expr_bookmark(action='APPLY')}"
    except RuntimeError as exc:                     # an operator's ERROR report raises in the background
        why = str(exc).strip()
    check("Load Settings with fewer bookmarks selects one that is there, and Apply applies it",
          [b.name for b in st.bookmarks] == ["one"] and st.bookmark_index == 0 and why == "{'FINISHED'}",
          f"row {st.bookmark_index} of {len(st.bookmarks)}: {why.splitlines()[-1][:90]}")
    said = []
    for action in ("APPLY", "REMOVE"):
        st.bookmark_index = 5                       # a row that isn't there (set by a script, say)
        try:
            said.append(f"ran: {bpy.ops.mfb.expr_bookmark(action=action)}")
        except RuntimeError as exc:
            said.append(str(exc).strip())
    check("Apply and Remove with no bookmark selected say so, and the list stays",
          all("bookmark" in s and "Traceback" not in s and "ran" not in s for s in said) and len(st.bookmarks) == 1,
          " | ".join(s.splitlines()[-1][:90] for s in said))
    st.bookmark_index = 0

    # --- a character assembled in centimetres, from a file that is then moved away
    src = out / "moved_away"
    src.mkdir(exist_ok=True)
    shutil.copy(head_path, src / "head.dna")
    units = scene.unit_settings.scale_length, scene.unit_settings.length_unit
    cm = assemble(AssembleOptions(head_dna=str(src / "head.dna"), name="CM", materials=False, metres=False,
                                  blend_shapes=False))["armatures"]["head"]
    st.armature = cm
    bpy.ops.mfb.expr_refresh()
    pick("jawOpen")
    bpy.ops.mfb.expr_previews()
    ctx.view_layer.update()
    row = [XU._head_mesh(cm), *sorted(bpy.data.collections["MFB_Previews"].objects, key=lambda o: o.location.x)]
    spans = [XU._world(o, XU.MIO.positions(o.data))[:, 0] for o in row]
    spans = [(float(x.min()), float(x.max())) for x in spans]
    apart = all(b[0] >= a[1] for a, b in zip(spans, spans[1:]))
    check("Preview Downstream in a character assembled in centimetres sets the previews side by side, next to the "
          "head", len(row) > 2 and apart, f"{len(row) - 1} previews; the head spans {spans[0][0]:.1f} to "
          f"{spans[0][1]:.1f}, the first two previews {spans[1][0]:.1f} to {spans[1][1]:.1f} and {spans[2][0]:.1f} "
          f"to {spans[2][1]:.1f}")
    bpy.ops.mfb.expr_delete_previews()
    bpy.ops.mfb.expr_match_joints()             # the first edit: a working copy, with the file it came from recorded
    working, moves = cm["mfb_head_dna"], st.status
    shutil.rmtree(src)
    try:
        why = f"ran: {bpy.ops.mfb.expr_match_joints()}"
    except RuntimeError as exc:
        why = str(exc).strip()
    check("Run Joints Matching says which file to put back when the DNA the head was assembled from is gone, and "
          "changes nothing", "moved_away" in why and "Traceback" not in why and cm["mfb_head_dna"] == working
          and Path(working).is_file() and st.status == moves, why.splitlines()[-1][:130])
    scene.unit_settings.scale_length, scene.unit_settings.length_unit = units
    st.armature = arm
    bpy.ops.mfb.expr_refresh()

    # --- a Pose Editor edit of the head that numbers its correctives anew: the expression list follows
    def stale():
        graph = XU._graph(arm)
        panel = {c: e.name for c, e in XU._panel_graph(arm).items()}
        return ([e.name for e in st.expressions if e.control not in graph or graph[e.control].name != e.name]
                or [f"the panel's {n}" for c, n in panel.items() if c not in graph or graph[c].name != n])

    ps = scene.mfb_pose
    ps.armature, ps.kind = arm, "head"
    XU._panel_graph(arm)                            # as the panel has it, drawn before the edit
    count = len(st.expressions)
    pick(max(e.name for e in st.expressions if e.is_psd and "pose" not in e.name and "." not in e.name))
    picked = st.expressions[st.expr_index].name
    raw = dna().definition.raw_control_names
    joint = next(pb.name for pb in arm.pose.bones
                 if pb.name in dna().definition.joint_names and f"{pb.name}.qx" not in raw)
    for pb in arm.pose.bones:
        pb.select = pb.name == joint
    ps.new_name = "test_UERBFSolver"
    bpy.ops.mfb.pose_new_solver()                   # its driver gets 4 raw controls, before every corrective
    old = stale()
    check("after a new Pose Editor solver on the head, every expression in the list has its control's new number, "
          "and the selected one stays selected", not old and len(st.expressions) == count
          and st.expressions[st.expr_index].name == picked,
          f"{len(old)} of {len(st.expressions)} point at another control ({', '.join(old[:2])}); selected: "
          f"{st.expressions[st.expr_index].name}")
    bpy.ops.mfb.expr_refresh()
    pick(picked)
    XU._panel_graph(arm)
    head_dna, read = dna(), {int(c) for c in dna().behavior.psd_columns}
    neck = next(i for i, s in enumerate(head_dna.rbf.solvers) if read & {
        int(c) for p in s.pose_indices for c in head_dna.rbf_ext.poses[int(p)].output_control_indices})
    ps.solver_index = neck
    bpy.ops.mfb.pose_delete_solver()                # the correctives that read its poses go with it
    old, left = stale(), len(XU._graph(arm))
    check("after Delete Solver on the solver the head's correctives read, the list has the expressions that are "
          "left, with their new numbers, and the selected one stays selected", not old
          and len(st.expressions) == left < count and st.expressions[st.expr_index].name == picked,
          f"{count} before, {left} in the DNA, {len(st.expressions)} listed, {len(old)} point at another control "
          f"({', '.join(old[:2])}); selected: {st.expressions[st.expr_index].name}")
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")

"""Headless test of Body Game LOD: the body at the level of detail the game shows it at.

blender -b --factory-startup --python tests/blender_body_lod_test.py -- <archetype DNA folder> <out_dir>

Epic's archetype head and body (SKM_Face.dna, SKM_Body.dna), assembled at LOD 0 only:
- the panel reads the body DNA when asked, then says what each LOD keeps by body part (LOD 2: no finger helper
  joints, no finger correctives), in red where a part keeps none;
- Preview at LOD 2 runs the body rig at LOD 2 (the face's stays at its own), builds the LOD 2 body mesh (skinned to
  LOD 2's joints only, deformed by the pose, not selectable, not rendered, left out of Export to Unreal) and hides the
  LOD 0 body in the view layer; the finger helper joints of a bent finger go to rest, the twist joints LOD 2 keeps
  still turn; a LOD change moves the preview (LOD 1: the half joints move again, the bulges don't);
- Preview again gives everything back: the LOD 0 body shows, the preview's mesh and collection are gone, every bone
  has the pose it had;
- the face's Game LOD preview and the body's share one preview: starting one ends the other, on one skeleton and on
  split skeletons; the Expression Editor shows the body's LOD and Preview next to its own Game LOD;
- the Pose Editor ends the body preview before reading a body pose; Apply Body ends it; Bake refuses it, naming
  where to switch it off; a baked character refuses to start one, and stopping one still works;
- undo of the preview, saving and reopening during it, then stopping.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import (bake, body_lod_ui as BLU, body_ui as BU, export_ue, expression_ui as XU,  # noqa: E402
                         game_lod as G, pose_ui, rig)
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

arch, out = (Path(a) for a in sys.argv[sys.argv.index("--") + 1:][:2])
out.mkdir(parents=True, exist_ok=True)
FACE, BODY = str(arch / "SKM_Face.dna"), str(arch / "SKM_Body.dna")
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


class Layout:
    """Stands in for a panel layout: records labels (text, alert), props and operators."""

    def __init__(self, log):
        self.__dict__["log"] = log

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "label":
                self.log.append(("label", kw.get("text", ""), bool(self.__dict__.get("alert"))))
            elif name in ("operator", "prop"):
                self.log.append((name, args[0] if name == "operator" else args[1], kw.get("depress", False)))
                if name == "operator":
                    return NS()
            return Layout(self.log)
        return call

    def __setattr__(self, name, value):
        self.__dict__[name] = value


def draw():
    log = []
    BLU.MFB_PT_body_lod.draw(type("P", (), {"layout": Layout(log)})(), ctx)
    return log


def texts(log):
    return [e[1] for e in log if e[0] == "label"]


def build(name, combine=True):
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
    res = assemble(AssembleOptions(head_dna=FACE, body_dna=BODY, name=name, materials=False, blend_shapes=False,
                                   combine_skeletons=combine))
    return res["armatures"]["body"], res["armatures"]["head"]


def body_meshes(arm, lod):
    return [o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "body"
            and o.data.name.split(".")[0] == f"body_lod{lod}_mesh"]


def bones(arm):
    return {pb.name: np.array(rig.pose_transforms(pb)) for pb in arm.pose.bones}


def at_rest(pb) -> bool:
    return max(abs(v) for v in (*pb.location, *pb.rotation_euler)) < 1e-6 and max(abs(v - 1) for v in pb.scale) < 1e-6


def bend(arm):
    """A bent index finger and arm: the finger and arm helper joints move."""
    arm.pose.bones["index_01_l"].rotation_euler = (0.0, 0.0, 0.9)
    arm.pose.bones["index_02_l"].rotation_euler = (0.0, 0.0, 0.9)
    arm.pose.bones["lowerarm_l"].rotation_euler = (0.0, 0.0, 1.0)
    arm.pose.bones["upperarm_l"].rotation_euler = (0.6, 0.0, 0.4)
    arm.pose.bones["hand_l"].rotation_euler = (0.5, 0.5, 0.5)         # turns the forearm's twist joints
    rig.update_rig(arm, force=True)
    ctx.view_layer.update()


try:
    mfb.register()
    arm, head = build("one")
    check("one skeleton for head and body", arm == head)
    ctx.scene.mfb_body.armature = arm
    st = ctx.scene.mfb_body_lod

    # --- the panel: read the DNA, then what each LOD keeps
    pose_ui.forget_dna(arm, "body")
    log = draw()
    check("before the body DNA is read, the panel offers to read it",
          ("operator", "mfb.body_lod_report", False) in log, log)
    check("Show What It Keeps reads it", bpy.ops.mfb.body_lod_report() == {"FINISHED"}
          and pose_ui.has_working_dna(arm, "body"))
    check("LOD 0: the whole rig", any("LOD 0: the whole body rig" in t for t in texts(draw())), texts(draw()))
    st.lod = 9
    check("the LOD is clamped to the body DNA's", G.body_lod(arm) == 3, G.body_lod(arm))
    st.lod = 2
    log = draw()
    fingers = next((e for e in log if e[0] == "label" and e[1] == "Fingers"), None)
    rows = [e[1] for e in log if e[0] == "label"]
    i = rows.index("Fingers") if "Fingers" in rows else -1
    check("LOD 2 keeps 38 of 210 finger joints, none of the 172 finger helpers or 58 finger correctives",
          rows[i + 1:i + 4] == ["38 of 210", "0 of 172", "0 of 58"], rows[i:i + 4])
    check("in red", fingers is not None and fingers[2])
    arms = rows.index("Arms")
    check("LOD 2 keeps 12 of the arms' 42 helpers (the twist joints)", rows[arms + 2] == "12 of 42", rows[arms:arms + 4])
    check("the mesh line", any(t.startswith("body_lod2_mesh: 3,328 of 30,455 vertices") for t in rows), rows[:4])

    # --- preview at LOD 2
    bend(arm)
    before = bones(arm)
    moved = [pb for pb in arm.pose.bones if not at_rest(pb)]
    finger_helpers = [pb for pb in moved if pb.name.startswith(("index_", "thumb_", "middle_", "ring_", "pinky_"))
                      and not pb.name.endswith(("_01_l", "_02_l", "_03_l", "_metacarpal_l"))]
    halves = [pb for pb in finger_helpers if "_half_" in pb.name]
    bulges = [pb for pb in finger_helpers if "_half_" not in pb.name]
    lod2 = {pose_ui.working_dna(arm, "body").definition.joint_names[int(j)]
            for j in pose_ui.working_dna(arm, "body").definition.lod_joints.for_lod(2)}
    twists = [pb for pb in moved if "_twist_0" in pb.name and pb.name in lod2]
    check("at LOD 0 the bent finger moves its helper joints, half joints and others, and the arm its twist joints",
          halves and bulges and twists, f"{len(halves)} half, {len(bulges)} others, {len(twists)} twist")
    head0 = [o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "head" and o.visible_get()]
    body0 = body_meshes(arm, 0)[0]
    check("Preview starts", bpy.ops.mfb.body_lod_preview() == {"FINISHED"} and G.previewing(arm, "body"))
    rig._on_update()
    ctx.view_layer.update()
    check("the body rig runs at LOD 2, the face's at its own", (rig.rig_lod(arm, "body"), rig.rig_lod(arm, "head"))
          == (2, 0))
    built = body_meshes(arm, 2)
    check("the LOD 2 body is built", len(built) == 1 and built[0].get(G.PROP_BUILT), built)
    b2 = built[0] if built else None
    groups = {g.name for g in b2.vertex_groups} if b2 else set()
    check("skinned to LOD 2's joints only", groups and groups <= lod2, len(groups - lod2))
    check("not selectable, not rendered", b2 is not None and b2.hide_select and b2.hide_render)
    check("the LOD 0 body is hidden, the head isn't", not body0.visible_get() and all(o.visible_get() for o in head0))
    if b2 is not None:
        dg = ctx.evaluated_depsgraph_get()
        posed = np.array([v.co for v in b2.evaluated_get(dg).data.vertices])
        rest = np.array([v.co for v in b2.data.vertices])
        check("the pose deforms it", np.abs(posed - rest).max() > 1e-3, f"{np.abs(posed - rest).max():.4f}")
    check("the finger helpers are at rest", all(at_rest(pb) for pb in finger_helpers))
    check("the twist joints LOD 2 keeps still turn", all(not at_rest(pb) for pb in twists),
          [pb.name for pb in twists if at_rest(pb)])
    check("the status says what is lost", "no finger helper joints" in st.status, st.status)
    names = [o.name for o in export_ue.export_meshes(arm, ctx.scene)[0]]
    check("Export to Unreal leaves the preview's mesh out", b2 is not None and b2.name not in names)
    check("Bake refuses, and says where to end the preview",
          "Body Game LOD" in bake.problem(arm, ctx.scene), bake.problem(arm, ctx.scene))
    log = draw()
    check("the Preview button is down", ("operator", "mfb.body_lod_preview", True) in log)

    # --- a LOD change moves the preview
    st.lod = 1
    rig._on_update()
    check("LOD 1: the preview moves", G.preview_lod(arm) == 1 and len(body_meshes(arm, 1)) == 1
          and not body_meshes(arm, 2))
    check("the half joints move again, the others don't", all(not at_rest(pb) for pb in halves)
          and all(at_rest(pb) for pb in bulges))

    # --- stop: everything back
    coll = arm[rig.PROP_LOD_PREVIEW]["collection"].name
    check("Preview again stops", bpy.ops.mfb.body_lod_preview() == {"FINISHED"} and not G.previewing(arm))
    rig._on_update()
    worst = max(float(np.abs(np.array(rig.pose_transforms(arm.pose.bones[n])) - v).max()) for n, v in before.items())
    check("every bone has its pose back", worst < 1e-5, f"{worst:.2e}")
    check("the LOD 0 body shows again, the preview's mesh and collection are gone",
          body0.visible_get() and not body_meshes(arm, 1) and coll not in bpy.data.collections)
    check("the body rig runs at its own LOD again", rig.rig_lod(arm, "body") == 0)

    # --- one preview at a time: the face's and the body's
    xst = ctx.scene.mfb_expr
    xst.armature = arm
    bpy.ops.mfb.body_lod_preview()
    bpy.ops.mfb.expr_game_lod_preview()
    check("the face's preview ends the body's", G.preview_kind(arm) == "head")
    bpy.ops.mfb.body_lod_preview()
    check("and the body's ends the face's", G.preview_kind(arm) == "body")
    check("the panel says the face's preview would end only while it runs",
          not any("face's Game LOD" in t for t in texts(draw())))
    log = []
    BLU.draw_in_expression_editor(Layout(log), ctx, arm)
    check("the Expression Editor shows the body's LOD and Preview",
          ("prop", "face_lod", False) in log and ("operator", "mfb.body_lod_preview", True) in log, log)
    check("its Body LOD is the body's", st.face_lod == G.body_lod(arm) == 1)
    bpy.ops.mfb.expr_game_lod_preview()
    check("the face's Preview button starts the face's (it wasn't down)", G.preview_kind(arm) == "head")
    G.stop(arm)

    # --- the Pose Editor and Apply Body end it
    bpy.ops.mfb.body_lod_preview()
    pose_ui.bone_delta(arm, "body", "index_01_l")
    check("the Pose Editor ends it before reading a body pose", not G.previewing(arm))
    bpy.ops.mfb.body_lod_preview()
    check("a pose of the head ends it too", (pose_ui.bone_delta(arm, "head", "head") is not None)
          and not G.previewing(arm))
    G.start(arm, pose_ui.working_dna(arm, "head"), 1)
    pose_ui.bone_delta(arm, "body", "index_01_l")
    check("a body pose leaves the face's preview on", G.previewing(arm, "head"))
    G.stop(arm)
    bpy.ops.mfb.body_lod_preview()
    me = body0.data
    points = me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices
    for k in range(0, 2000, 7):                 # a small bump on the body: 2 mm
        points[k].co.z += 0.002
    said = []
    try:
        done = BU.apply_body(NS(report=lambda kind, text: said.append(text)), ctx, arm)
    except XU._Refused as exc:
        done = str(exc)
    check("Apply Body works during the preview, and ends it", done == {"FINISHED"} and not G.previewing(arm),
          f"{done} {said[:2]}")
    check("the LOD 0 body shows again", body0.visible_get())

    # --- baked: no new preview, but one running stops
    bpy.ops.mfb.body_lod_preview()
    arm[rig.PROP_BAKE] = {"strips": []}
    check("a baked character's preview still stops", bpy.ops.mfb.body_lod_preview() == {"FINISHED"}
          and not G.previewing(arm))
    try:
        refused = bpy.ops.mfb.body_lod_preview() == {"CANCELLED"}
    except RuntimeError as exc:                 # the operator's error report
        refused = "Un-bake" in str(exc)
    check("a baked character refuses a new one", refused and not G.previewing(arm))
    del arm[rig.PROP_BAKE]

    # --- undo, save and reopen
    name = arm.name
    bpy.ops.ed.undo_push(message="before")
    bpy.ops.mfb.body_lod_preview()
    bpy.ops.ed.undo_push(message="preview")
    for _ in range(3):
        bpy.ops.ed.undo()
        if not G.previewing(bpy.data.objects[name]):
            break
    arm = bpy.data.objects[name]
    body0 = body_meshes(arm, 0)[0]
    rig._on_update()
    check("undo takes the preview back", not G.previewing(arm) and body0.visible_get()
          and rig.rig_lod(arm, "body") == 0)
    ctx.scene.mfb_body.armature = arm
    bpy.ops.mfb.body_lod_preview()
    bend(arm)
    rig._on_update()
    before = bones(arm)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "one.blend"))
    bpy.ops.wm.open_mainfile(filepath=str(out / "one.blend"))
    arm = bpy.data.objects[name]
    ctx.scene.mfb_body.armature = arm
    check("the preview is saved with the file", G.previewing(arm, "body") and rig.rig_lod(arm, "body") == 1)
    check("and stops after reopening", bpy.ops.mfb.body_lod_preview() == {"FINISHED"} and not G.previewing(arm)
          and body_meshes(arm, 0)[0].visible_get() and not body_meshes(arm, 1))

    # --- split skeletons: still one preview per character
    body, head = build("split", combine=False)
    check("two skeletons", body != head)
    ctx.scene.mfb_body.armature = body
    ctx.scene.mfb_expr.armature = head
    check("they are partners", G.partners(body) == [head] and G.partners(head) == [body])
    ctx.scene.mfb_body_lod.lod = 2
    bpy.ops.mfb.body_lod_preview()
    check("the body previews on its own armature", G.previewing(body, "body") and rig.rig_lod(body, "body") == 2)
    check("the panel doesn't offer the body's LOD in the Expression Editor of a split head",
          not (lambda log: (BLU.draw_in_expression_editor(Layout(log), ctx, head), log)[1])([]))
    bpy.ops.mfb.expr_game_lod_preview()
    check("the face's preview ends the body's", G.previewing(head, "head") and not G.previewing(body))
    check("the body panel says the face's would end", any("face's Game LOD" in t for t in texts(draw())))
    bpy.ops.mfb.body_lod_preview()
    check("and the other way round", G.previewing(body, "body") and not G.previewing(head))
    G.stop(body)
    check("stopped", not G.previewing(body) and body_meshes(body, 0)[0].visible_get())
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if results and all(results) else 1)

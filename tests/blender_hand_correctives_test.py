"""Headless test of Hand Corrective Poses (#170): the Pose Editor's Hand Corrective Poses panel.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_hand_correctives_test.py -- <archetype_folder> <out_dir>

Assembles the archetype body, then: Add Hand Poses (twelve poses on the body's own solvers, nothing driven; a second
time adds nothing), which way the poses turn the hand in Blender, the live rig reading them, Sculpt Hand and Fit
Helper Joints on a sculpt the helper joints can make (the fit finds them, the live rig then gives back the sculpt),
the limits on a sculpt they can't, what Fit and Sculpt refuse (changing nothing), Mirror to Other Hand, undo,
Validate for MetaHuman Creator and Export DNA. Needs Epic's archetype DNA, so it doesn't run in CI.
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
from mfb.blender import hand_correctives_ui as HU, meshio as MIO, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core import hand_correctives as H  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "hand_test.blend"))      # working copies go next to it
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(body_dna=scan.body, name="H", materials=False))
arm = res["armatures"]["body"]
st = bpy.context.scene.mfb_pose
hs = bpy.context.scene.mfb_hand_correctives
body = [o for o in arm.children if o.type == "MESH" and o.get("mfb_mesh_index") == 0][0]
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def dna():
    return pose_ui.working_dna(arm, "body")


def pose_names():
    return [p.name for p in dna().rbf.poses]


def select_pose(name):
    d = dna()
    pi = pose_names().index(name)
    si = next(i for i, s in enumerate(d.rbf.solvers) if pi in [int(p) for p in s.pose_indices])
    st.solver_index = si
    st.pose_index = [p.index for p in st.poses].index(pi)


def head(name):
    return np.array(arm.matrix_world @ arm.pose.bones[name].head)


def coords():
    return HU._coords(bpy.context, body)


def set_quat(name, q):
    pb = arm.pose.bones[name]
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion((float(q[3]), float(q[0]), float(q[1]), float(q[2])))


def rest_drivers():
    for s in "lr":
        for n in ("hand", "thumb_01", "index_01", "middle_01", "ring_01", "pinky_01"):
            set_quat(f"{n}_{s}", (0, 0, 0, 1))
    bpy.context.view_layer.update()
    rig.update_rig(arm, force=True)


def run(op, **kw):
    """An operator's result, without the traceback bpy.ops prints for a refusal."""
    try:
        return op(**kw)
    except RuntimeError as exc:
        return {"ERROR", str(exc)}


class Recorder:
    """Records what a panel draws: operators and labels."""

    def __init__(self, ops, labels):
        self.ops, self.labels, self.enabled = ops, labels, True

    def operator(self, idname, **_k):
        self.ops.append(idname)
        return type("Op", (), {})()

    def label(self, text="", **_k):
        self.labels.append(text)

    def __getattr__(self, name):
        if name in ("row", "column", "box", "split"):
            return lambda *a, **k: self
        return lambda *a, **k: None


try:
    st.armature = arm; st.kind = "body"
    bpy.ops.mfb.pose_unpack()
    ops, labels = [], []
    HU.MFB_PT_pose_hands.draw(type("P", (), {"layout": Recorder(ops, labels)})(), bpy.context)
    check("the panel sits in the Pose Editor and offers Add Hand Poses, Sculpt Hand, Fit and Mirror",
          HU.MFB_PT_pose_hands.bl_parent_id == "MFB_PT_pose"
          and ops == ["mfb.hand_add_poses", "mfb.hand_sculpt", "mfb.hand_fit", "mfb.hand_mirror"], ops)
    before = (arm[rig.PROP_BODY_DNA], len(pose_names()), len(dna().rbf.solvers))

    # --- Add Hand Poses
    check("Add Hand Poses", bpy.ops.mfb.hand_add_poses() == {"FINISHED"})
    added = [n for n in pose_names() if "_spread_" in n or "_across_" in n or "_side_" in n]
    d = dna()
    driven = [E.joint_column(d, c) if (c := E.pose_control(d, pose_names().index(n), create=False)) >= 0 else {}
              for n in added]
    check("twelve poses, on the body's own solvers (no new solver), nothing driven yet, in a new working copy",
          len(added) == 12 and len(d.rbf.solvers) == before[2] and len(pose_names()) == before[1] + 12
          and not any(driven) and arm[rig.PROP_BODY_DNA] != before[0], sorted(added))
    check("the first added pose is the one selected", st.poses[st.pose_index].name == "index_l_01_spread_020",
          st.poses[st.pose_index].name)
    path = arm[rig.PROP_BODY_DNA]
    check("a second time adds nothing, and changes nothing",
          run(bpy.ops.mfb.hand_add_poses) != {"FINISHED"} and arm[rig.PROP_BODY_DNA] == path
          and len(pose_names()) == before[1] + 12, hs.status)

    # --- which way the poses turn the hand, in Blender
    plan = {p.name: p for p in H.hand_poses(read_dna(scan.body, geometry=False)).poses}
    rest = {n: head(n) for n in ("index_02_l", "middle_01_l", "middle_02_l", "thumb_03_l", "pinky_01_l",
                                 "index_01_l", "thumb_01_l")}
    set_quat("index_01_l", plan["index_l_01_spread_020"].target)
    bpy.context.view_layer.update()
    spread = np.linalg.norm(head("index_02_l") - rest["middle_02_l"]) - np.linalg.norm(rest["index_02_l"]
                                                                                       - rest["middle_02_l"])
    set_quat("index_01_l", (0, 0, 0, 1))
    set_quat("hand_l", plan["hand_l_side_thumb_20"].target)
    bpy.context.view_layer.update()
    across = rest["index_01_l"] - rest["pinky_01_l"]
    toward_thumb = float(np.dot(head("middle_02_l") - rest["middle_02_l"], across / np.linalg.norm(across)))
    set_quat("hand_l", (0, 0, 0, 1))
    set_quat("thumb_01_l", plan["thumb_l_01_across_045"].target)
    bpy.context.view_layer.update()
    closer = np.linalg.norm(head("thumb_03_l") - rest["pinky_01_l"]) < np.linalg.norm(rest["thumb_03_l"]
                                                                                      - rest["pinky_01_l"])
    rest_drivers()
    check("in Blender, spread opens the index away from the middle finger, the wrist bends toward the thumb, "
          "and the thumb comes across toward the little finger", spread > 0.002 and toward_thumb > 0.005 and closer,
          f"index {spread * 1000:.1f} mm further, middle finger {toward_thumb * 1000:.1f} mm toward the thumb")
    rt = rig.runtime(arm, "body")
    si = E.solver_index(dna(), "index_l_01_UERBFSolver")
    k = [int(p) for p in dna().rbf.solvers[si].pose_indices].index(pose_names().index("index_l_01_spread_020"))
    set_quat("index_01_l", plan["index_l_01_spread_020"].target)
    bpy.context.view_layer.update(); rig.update_rig(arm, force=True)
    w = rig.runtime(arm, "body").rig.rbf.last_weights.get(si)
    check("the live rig reads the new pose: at its target, its weight is 1", w is not None and abs(w[k] - 1) < 1e-3,
          w)
    rest_drivers()

    # --- refusals before editing
    select_pose("index_l_01_spread_020")
    path = arm[rig.PROP_BODY_DNA]
    check("Sculpt Hand and Fit Helper Joints refuse until a pose is being edited, and change nothing",
          run(bpy.ops.mfb.hand_sculpt) != {"FINISHED"} and run(bpy.ops.mfb.hand_fit) != {"FINISHED"}
          and arm[rig.PROP_BODY_DNA] == path and "Edit Selected" in hs.status, hs.status)

    # --- Sculpt Hand, then a sculpt the helper joints can make
    bpy.ops.mfb.pose_edit()
    n_obj = len(bpy.data.objects)
    smooth = body.modifiers.new("Smoother", "SUBSURF")
    check("Sculpt Hand refuses a body that shows a Subdivision modifier, names it, and makes nothing",
          run(bpy.ops.mfb.hand_sculpt) != {"FINISHED"} and "Smoother" in hs.status and len(bpy.data.objects) == n_obj
          and body.visible_get(), hs.status)
    smooth.show_viewport = False
    check("Sculpt Hand, with it hidden in the viewport", bpy.ops.mfb.hand_sculpt() == {"FINISHED"})
    sculpt = bpy.data.objects.get("SCULPT_index_l_01_spread_020")
    check("it makes SCULPT_<pose>, the body as posed, over it, and hides the body",
          sculpt is not None and len(bpy.data.objects) == n_obj + 1 and not body.visible_get()
          and np.abs(MIO.positions(sculpt.data, np.float64) - coords()).max() < 1e-5
          and sculpt[HU.PROP_SCULPT_POSE] == "index_l_01_spread_020", sculpt.name if sculpt else "none")
    check("Fit refuses a sculpt not yet sculpted, and changes nothing",
          run(bpy.ops.mfb.hand_fit) != {"FINISHED"} and arm[rig.PROP_BODY_DNA] == path and "as it is" in hs.status,
          hs.status)
    truth = {"index_01_side_inn_l": ((0, 0.002, 0.003), (0, 0, 0), (1, 1, 1)),
             "index_01_palm_l": ((0.001, 0, -0.002), (0.15, 0, 0), (1, 1, 1)),
             "index_metacarpal_slide_l": ((0, -0.002, 0), (0, 0, 0), (1, 1.15, 1))}
    for n, (loc, rot, scl) in truth.items():
        pb = arm.pose.bones[n]
        pb.location, pb.rotation_euler, pb.scale = loc, rot, scl
    bpy.context.view_layer.update()
    want = coords()
    expected = {n: pose_ui.bone_delta(arm, "body", n) for n in truth}
    for n in truth:
        pb = arm.pose.bones[n]
        pb.location, pb.rotation_euler, pb.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
    bpy.context.view_layer.update()
    MIO.set_positions(sculpt.data, want.astype(np.float32))
    sculpt.data.update()
    moved = np.linalg.norm(want - coords(), axis=1) > 1e-6
    smooth.show_viewport = True
    r = run(bpy.ops.mfb.hand_fit)
    check("Fit refuses while the Subdivision shows, and changes nothing", r != {"FINISHED"} and "Smoother" in hs.status
          and "broadcast" not in str(r) and arm[rig.PROP_BODY_DNA] == path, hs.status)
    smooth.show_viewport = False
    hs.stiffness = 1e-6                     # a sculpt the joints can make exactly: follow it as closely as they can
    check("Fit Helper Joints", bpy.ops.mfb.hand_fit() == {"FINISHED"}, hs.status)
    hs.stiffness = 0.01
    err = np.linalg.norm(coords()[moved] - want[moved], axis=1)
    d = dna()
    col = {d.definition.joint_names[j]: v for j, v in
           E.joint_column(d, E.pose_control(d, pose_names().index("index_l_01_spread_020"))).items()}
    off = {n: (np.abs(col[n] - expected[n]) / (0.03, 0.03, 0.03, 1, 1, 1, 0.02, 0.02, 0.02)).max() if n in col
           else np.inf for n in truth}                  # within 0.3 mm, 1 degree, 0.02 of scale
    others = max((np.abs(v[0:3]).max() for n, v in col.items() if n not in truth), default=0.0)
    check("the fit finds the helper moves that made the sculpt (the other helpers stay), and stores them as the "
          "pose's driven joints", err.max() < 1e-5 and max(off.values()) < 1 and others < 0.03
          and set(truth) <= {x.name for x in st.driven},
          f"{int(moved.sum())} vertices sculpted, now {err.max() * 1000:.4f} mm from it at most; {len(col)} driven "
          f"joints, off by {max(off.values()):.2f} of the tolerance, others moved {others * 10:.3f} mm at most")
    check("the sculpt is hidden and the body shown again, the result in the log",
          not sculpt.visible_get() and body.visible_get() and any("Fitted" in m.text for m in st.log))
    bpy.ops.mfb.pose_finish()
    set_quat("index_01_l", plan["index_l_01_spread_020"].target)
    bpy.context.view_layer.update(); rig.update_rig(arm, force=True); bpy.context.view_layer.update()
    err = np.linalg.norm(coords()[moved] - want[moved], axis=1)
    check("the live rig then gives back the sculpt in that pose", err.max() < 1e-5, f"{err.max() * 1000:.4f} mm")
    rest_drivers()

    # --- a sculpt they can't make: one vertex pulled 5 cm
    select_pose("index_l_01_spread_020")
    bpy.ops.mfb.pose_edit()
    sculpt.hide_set(False)
    now = coords()
    pulled = now.copy()
    v = int(np.argmax(moved))
    pulled[v] += (0.05, 0, 0)
    MIO.set_positions(sculpt.data, pulled.astype(np.float32)); sculpt.data.update()
    hs.max_move = 1.0
    check("Fit on one vertex pulled 5 cm", bpy.ops.mfb.hand_fit() == {"FINISHED"}, hs.status)
    furthest = max(np.linalg.norm(arm.pose.bones[x.name].location) for x in st.driven)
    check("no joint goes further than Most a Joint Moves (1 cm), and the log names those held back",
          furthest <= 0.01 + 1e-6 and any("limit held back" in m.text for m in st.log), f"{furthest * 100:.2f} cm")
    hs.max_move = 3.0

    # --- a sculpt made in another pose
    bpy.ops.mfb.pose_finish()
    select_pose("ring_l_01_spread_020")
    bpy.ops.mfb.pose_edit()
    path = arm[rig.PROP_BODY_DNA]
    check("Fit refuses a sculpt made in another pose, and changes nothing",
          run(bpy.ops.mfb.hand_fit) != {"FINISHED"} and arm[rig.PROP_BODY_DNA] == path and "Sculpt Hand" in hs.status,
          hs.status)
    bpy.ops.mfb.pose_finish()
    rest_drivers()

    # --- Mirror to Other Hand
    select_pose("index_l_01_spread_020")
    check("Mirror to Other Hand", bpy.ops.mfb.hand_mirror() == {"FINISHED"})
    d = dna()
    left = E.joint_column(d, E.pose_control(d, pose_names().index("index_l_01_spread_020")))
    right = E.joint_column(d, E.pose_control(d, pose_names().index("index_r_01_spread_020")))
    names = d.definition.joint_names
    check("the right pose gets a driven joint for each of the left one's", sorted(names[j] for j in right)
          == sorted(E.mirror_name(names[j]) for j in left), len(right))
    for n in ("index_01_l", "index_01_r"):
        set_quat(n, plan["index_l_01_spread_020"].target)
    bpy.context.view_layer.update(); rig.update_rig(arm, force=True); bpy.context.view_layer.update()
    worst = 0.0
    for j in left:
        n = names[j]
        moved_l = np.array(arm.pose.bones[n].head) - np.array(arm.data.bones[n].head_local)
        moved_r = np.array(arm.pose.bones[E.mirror_name(n)].head) - np.array(arm.data.bones[E.mirror_name(n)].head_local)
        worst = max(worst, float(np.abs(moved_r - moved_l * (-1, 1, 1)).max()))
    check("in both spread poses, the right hand's helpers move as the left ones' mirror image", worst < 1e-4,
          f"{worst * 1000:.4f} mm")
    rest_drivers()

    # --- undo
    if bpy.app.background:                  # in a window, undo would stop the test runner
        name = arm.name
        bpy.ops.ed.undo_push(message="Before")
        kept = arm[rig.PROP_BODY_DNA]
        hs.spread, hs.thumb, hs.wrist, hs.left, hs.right = True, False, False, True, True
        hs.spread_angle = 35.0
        bpy.ops.mfb.hand_add_poses()
        made = "index_l_01_spread_035" in pose_names()
        bpy.ops.ed.undo_push(message="Add")
        bpy.ops.ed.undo()
        arm, st = bpy.data.objects[name], bpy.context.scene.mfb_pose
        check("undo gives back the DNA from before Add Hand Poses", made and arm[rig.PROP_BODY_DNA] == kept
              and "index_l_01_spread_035" not in pose_names())

    # --- Validate for MetaHuman Creator, Export DNA
    st.log.clear()
    bpy.ops.mfb.pose_validate(target="MHC")
    warn = [m.text for m in st.log if m.level == "WARNING"]
    check("Validate for MetaHuman Creator says Creator can't take the added poses back, as a warning",
          any("RBF poses added" in t and "can't take them back" in t for t in warn)
          and not any(m.level == "ERROR" for m in st.log), warn)
    st.export_path = str(out / "hands_body.dna")
    bpy.ops.mfb.pose_export(geometry=False)
    back = read_dna(out / "hands_body.dna", geometry=False)
    E.ensure_rbf_layers(back)
    bn = [p.name for p in back.rbf.poses]
    col = E.joint_column(back, E.pose_control(back, bn.index("index_r_01_spread_020"), create=False))
    check("Export DNA writes the hand poses and their driven joints, and RigLogic validation finds no error",
          {"index_l_01_spread_020", "hand_r_side_pinky_30", "thumb_l_01_across_045"} <= set(bn) and len(col) >= 3
          and not [m for m in E.validate_riglogic(back) if m.level == "ERROR"])
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

"""Headless test of the Pose Stress Test (#85): its panel, Run Test, a pose shown and coloured, Rest Pose.

blender -b --factory-startup --python tests/blender_stress_test.py -- <template.dna> <SKM_Body.dna> <out_dir>
"""
import copy
import json
import sys
import tempfile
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
from mfb.blender import expression_ui as XU, pose_ui, rig, stress_test as ST  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import dna_edit as E, expression as X, stress as S  # noqa: E402
from mfb.core.skeleton import local_matrices, world_matrices  # noqa: E402

head_path, body_path, out = sys.argv[sys.argv.index("--") + 1:][:3]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="stress_", dir=out))
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


class Layout:
    def __init__(self, calls=None):
        self.calls = [] if calls is None else calls

    def label(self, text="", icon="NONE"):
        self.calls.append(("label", text, icon))

    def prop(self, data, attr, **kw):
        self.calls.append(("prop", attr, kw.get("text")))

    def operator(self, idname, text="", icon="NONE", **kw):
        self.calls.append(("op", idname))
        return NS()

    def template_list(self, *args, **kw):
        self.calls.append(("list", args[3]))

    row = column = lambda self, align=False: Layout(self.calls)
    box = lambda self: Layout(self.calls)


def draw():
    rec = Layout()
    ST.MFB_PT_stress.draw(NS(layout=rec), bpy.context)
    return rec.calls


def run():
    """Run Test: (its result, the error it reported or "")."""
    try:
        return bpy.ops.mfb.stress_run(), ""
    except RuntimeError as exc:
        return {"CANCELLED"}, str(exc)


def pick(name, part="head"):
    st.index = next(i for i, it in enumerate(st.results) if it.name == name and it.part == part)


def owned(obj):
    return S.owned_colours(obj.data)


def painted(obj):
    """How many vertices the test's colours mark (not grey)."""
    attr = owned(obj)
    if attr is None:
        return -1
    c = np.zeros(len(attr.data) * 4, np.float32)
    attr.data.foreach_get("color", c)
    return int((np.abs(c.reshape(-1, 4) - S.COLOURS[0]).max(1) > 1e-6).sum())


try:
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "stress_test.blend"))
    mfb.register()
    res = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path, name="S", materials=False))
    arm = res["armatures"]["head"]
    body_arm = XU._body_owner(arm)
    sc = bpy.context.scene
    sc.mfb_expr.armature = arm
    st = sc.mfb_stress
    head = next(o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == "head_lod0_mesh")
    body = ST._skin_mesh(arm, "body")[0]
    root = arm.pose.bones[rig.FACE_ROOT]
    jaw_attr = rig.raw_attr_name("CTRL_expressions.jawOpen")
    check("assembled: a face and a body, the body's rig found", body_arm is not None and body is not None
          and head is not None, f"{arm.name}, {body_arm and body_arm.name}")

    # --- the panel, and a character with no edits
    calls = draw()
    check("the panel: Face/Body/Both, the kinds of pose, Compare With, Limit, colours, Run Test, Rest Pose",
          [c[1] for c in calls if c[0] in ("prop", "op")] == ["test", "expressions", "combinations", "joint_poses",
                                                              "head_reference", "factor", "colours", "mfb.stress_run",
                                                              "mfb.stress_rest"], str(calls))
    r, err = run()
    check("no edits yet: nothing to compare with, refused", r == {"CANCELLED"} and "no edits yet" in err, err)

    # --- an edit: jawOpen's shape four times over, saved as the working copies are
    original = rig.head_dna_path(arm)
    dna = pose_ui.working_dna(arm, "head")
    jaw = dna.definition.raw_control_names.index("CTRL_expressions.jawOpen")
    for t in dna.meshes[0].blend_shapes:
        if t.channel in X.channels_for(dna, jaw):
            t.deltas = t.deltas * 4.0
    pose_ui._write_working_copies([(arm, "head")])
    check("the edit is in a working copy, the original recorded", rig.head_dna_path(arm) != original
          and ST.reference_path(st, arm, "head") == original)

    st.combinations = st.joint_poses = False
    r, err = run()
    names = [it.name for it in st.results]
    check("Run Test, expressions only: the sculpted expression is listed, with its problems", r == {"FINISHED"}
          and "jawOpen" in names and all(it.kind == S.EXPRESSION and it.part == "head" and it.problems > 0
                                         and it.summary for it in st.results), f"{err} {names[:6]}")
    check("the worst first: the sculpted expression", st.results[0].name == "jawOpen",
          str([(it.name, it.problems) for it in st.results][:5]))
    check("expressions the edit doesn't touch aren't listed", "browDownL" not in names and "eyeBlinkL" not in names)
    check("the status says how many poses break, of how many", "of 251 face poses" in st.status, st.status)
    check("nothing is shown or coloured yet", st.index == -1 and owned(head) is None and root[jaw_attr] == 0.0)
    check("the panel shows the list", ("list", "results") in draw())

    # --- a line clicked: the pose shown, the problems coloured
    pick("jawOpen")
    item = st.results[st.index]
    check("the pose is shown: jawOpen at 1 in Raw mode", root[jaw_attr] == 1.0 and arm[rig.PROP_DRIVE] == "RAW"
          and st.status.startswith("Face: jawOpen:"), st.status)
    check("the head is coloured where it breaks, as many vertices as listed", painted(head) == item.problems
          and head.data.color_attributes.active_color == owned(head), f"{painted(head)} vs {item.problems}")
    head.data.color_attributes.new("Paint", "FLOAT_COLOR", "POINT")
    check("a colour layer of the user's is not the test's", owned(head) is not None and len(
        head.data.color_attributes) == 2)
    st.colours = False
    pick("jawOpen")
    check("Colour Problems off: the pose shown, no colours", owned(head) is None and root[jaw_attr] == 1.0
          and head.data.color_attributes.get("Paint") is not None)
    st.colours = True
    pick("jawOpen")
    r = bpy.ops.mfb.stress_rest()
    check("Rest Pose: the face at rest, the colours gone, nothing picked", r == {"FINISHED"} and root[jaw_attr] == 0.0
          and owned(head) is None and st.index == -1 and head.data.color_attributes.get("Paint") is not None)

    arm[rig.PROP_EDITING] = "head"
    pick("jawOpen")
    check("while the Pose Editor holds the head, nothing is shown", "Finish editing" in st.status
          and root[jaw_attr] == 0.0, st.status)
    r, err = None, ""
    try:
        bpy.ops.mfb.stress_rest()
    except RuntimeError as exc:
        err = str(exc)
    check("nor put at rest", "Finish editing" in err, err)
    del arm[rig.PROP_EDITING]

    # --- Compare With: a file picked
    st.head_reference = str(out / "gone.dna")
    r, err = run()
    check("a reference that isn't there: refused, the list kept as it was", r == {"CANCELLED"} and "Can't find" in err
          and [it.name for it in st.results] == ["jawOpen"], err)
    st.head_reference = rig.head_dna_path(arm)
    r, err = run()
    check("compared with the edited DNA itself: nothing breaks", r == {"FINISHED"} and not st.results
          and st.status.startswith("None of 251 face poses"), st.status)
    st.head_reference = ""

    # --- the list goes stale with the next edit
    run()
    check("a fresh list isn't stale", ST.stale(bpy.context, st, arm) == "")
    pose_ui._write_working_copies([(arm, "head")])
    why = ST.stale(bpy.context, st, arm)
    check("after another edit, the panel says to run the test again", "changed since the test" in why, why)

    # --- the body: a crumpled elbow shows in the arm's joint poses
    bdna = pose_ui.working_dna(body_arm, "body")
    d = bdna.definition
    joints_at = world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations), d.joint_parents)[:, :3, 3]
    elbow = joints_at[d.joint_names.index("lowerarm_l")]
    mesh = bdna.meshes[ST.mesh_index(bdna, "body")]
    mesh.positions = mesh.positions.copy()
    close = np.argsort(np.linalg.norm(mesh.positions - elbow, axis=1))[:150]
    mesh.positions[close] += np.random.default_rng(1).normal(0, 1.5, (len(close), 3))
    pose_ui._write_working_copies([(body_arm, "body")])
    st.test = "BODY"
    r, err = run()
    check("the body has joint poses only: refused with them off", r == {"CANCELLED"} and "Joint Poses" in err, err)
    st.joint_poses = True
    st.test = "BOTH"
    calls = draw()
    check("Both: a reference field for the face and one for the body",
          [c[1] for c in calls if c[0] == "prop"][4:6] == ["head_reference", "body_reference"])
    r, err = run()
    parts = {it.part for it in st.results}
    arm_poses = [it.name for it in st.results if it.part == "body"]
    check("Both: the body's arm poses are listed, no leg pose", r == {"FINISHED"} and "body" in parts
          and any(n.startswith(("lowerarm_l", "upperarm_l")) for n in arm_poses)
          and not any(n.startswith(("calf_", "thigh_")) for n in arm_poses), f"{err} {arm_poses[:5]}")
    check("Both: the face is tested too", "face and body poses" in st.status, st.status)
    name = next(n for n in arm_poses if n.startswith("lowerarm_l"))
    pb = body_arm.pose.bones["lowerarm_l"]
    mode = pb.rotation_mode
    pick(name, "body")
    q = pb.matrix_basis.to_quaternion()
    check("a joint pose shown: its driver joint turned, the body coloured", abs(q.w) < 0.999 and painted(body) > 0
          and owned(head) is None, f"{st.status} {tuple(q)}")
    check("... in the rotation mode the joint had, so its keys play on", pb.rotation_mode == mode, pb.rotation_mode)
    bpy.ops.mfb.stress_rest()
    check("Rest Pose: the driver joint back at rest, the body's colours gone",
          np.allclose(np.array(pb.matrix_basis.to_3x3()), np.eye(3), atol=1e-6) and owned(body) is None)

    # --- the DNA changes before a line is clicked: the pose is found by name, not by number
    tested, count = pose_ui.working_dna(body_arm, "body"), len(bdna.definition.raw_control_names)
    changed = copy.deepcopy(tested)
    joints = [n for n in changed.definition.joint_names
              if f"{n}.qx" not in changed.definition.raw_control_names and n in body_arm.pose.bones][:2]
    E.ensure_quat_raw_controls(changed, joints[0])                      # as Hand Corrective Poses does
    pose_ui.replace_dna(body_arm, "body", changed)
    pick(name, "body")
    q = pb.matrix_basis.to_quaternion()
    check("driver joints added since the test: a line still shows its own pose", abs(q.w) < 0.999
          and len(changed.definition.raw_control_names) == count + 4, st.status)
    bpy.ops.mfb.stress_rest()
    st.results[st.results.find(name)].raw = json.dumps(
        [[f"{joints[0]}.q{c}", v] for c, v in zip("xyzw", (.5, 0, 0, .866))])
    other = copy.deepcopy(tested)                   # the version before, with another joint added in its place
    E.ensure_quat_raw_controls(other, joints[1])
    pose_ui.replace_dna(body_arm, "body", other)
    turned = body_arm.pose.bones[joints[1]]
    pick(name, "body")
    check("... a joint the DNA has no more: refused, no other joint turned in its place", "run it again" in st.status
          and np.allclose(np.array(turned.matrix_basis.to_3x3()), np.eye(3), atol=1e-6), st.status)
    pose_ui.replace_dna(body_arm, "body", tested)
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if results and all(results) else 1)

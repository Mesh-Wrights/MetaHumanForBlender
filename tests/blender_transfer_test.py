"""Headless test of Expression Transfer (#92) in the Expression Editor.

blender -b --factory-startup --python tests/blender_transfer_test.py -- <template.dna> <out_dir>

Two characters: A from the template, B from a copy of it whose face is wider. Expressions sculpted on A are carried
onto B. Keep Combinations keeps B's combined poses, with the joints copied or not, and the edit layer of a transfer
takes out all of it.
"""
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
from mfb.blender import edit_layers as L, expression_transfer as ET, expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import dna_edit as E, expression as X, transfer as TR  # noqa: E402
from mfb.core.riglogic import RigLogic  # noqa: E402
from mfb.core.wrap import posed  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="transfer_", dir=out))
ctx = bpy.context
results = []
WIDER = np.array([1.2, 1.0, 1.05])      # B's face against A's, in the DNA's axes (x is across the face)


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


class Layout:
    def __init__(self, calls=None):
        self.calls = [] if calls is None else calls

    def prop(self, data, attr, **kw):
        self.calls.append(("prop", attr))

    def operator(self, idname, text="", icon="NONE", **kw):
        self.calls.append(("op", idname, text))
        return NS()

    row = lambda self, align=False: Layout(self.calls)


def run(**kw):
    """Transfer: None if it finished, else the error it gave."""
    try:
        done = bpy.ops.mfb.expr_transfer(**kw)
    except RuntimeError as exc:
        return str(exc)
    return None if done == {"FINISHED"} else f"returned {done}"


def dna(arm):
    return pose_ui.working_dna(arm, "head")


def control(arm, name):
    return next(c for c, e in X.expression_graph(dna(arm)).items() if e.name == name)


def movement(arm, name):
    """How far the head moves from its neutral in an expression, from its working DNA (DNA units)."""
    d = dna(arm)
    return posed(d, 0, {f"CTRL_expressions.{name}": 1.0}) - posed(d, 0, {})


def pick(name):
    st.expr_index = [e.name for e in st.expressions].index(name)


try:
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "transfer_test.blend"))
    mfb.register()
    wide = read_dna(head_path)
    m = wide.meshes[0]
    m.positions = np.asarray(m.positions, np.float64) * WIDER
    wide_path = out / "wide.dna"
    write_dna(wide, str(wide_path))
    a = assemble(AssembleOptions(head_dna=head_path, name="A", materials=False, lods={0}))["armatures"]["head"]
    b = assemble(AssembleOptions(head_dna=str(wide_path), name="B", materials=False, lods={0}))["armatures"]["head"]
    st, ts = ctx.scene.mfb_expr, ctx.scene.mfb_transfer
    st.armature = b
    bpy.ops.mfb.expr_refresh()
    st.mode = "EXPRESSION"
    head = XU._head_mesh(b)
    mi = int(head["mfb_mesh_index"])
    surface = ET._surface(dna(b), mi)
    check("assembled: A from the template, B with a wider face", mi == 0 and np.allclose(
        np.asarray(dna(b).meshes[0].positions), np.asarray(dna(a).meshes[0].positions) * WIDER, atol=1e-4))

    # --- the panel, and what it refuses
    rec = Layout()
    ET.MFB_PT_expression_transfer.draw(NS(layout=rec), ctx)
    check("the panel: From, Fit, Strength, Copy Joints, Transfer and Transfer All Changed",
          rec.calls == [("prop", "source"), ("prop", "adapt"), ("prop", "strength"), ("prop", "joints"),
                        ("op", "mfb.expr_transfer", "Transfer"),
                        ("op", "mfb.expr_transfer", "Transfer All Changed")], str(rec.calls))
    check("the panel shows in Expression Poses only", ET.MFB_PT_expression_transfer.poll(ctx))
    pick("mouthCornerPullL")
    err = run()
    check("nothing picked under From: refused", err and "Pick the character to copy from" in err, err)
    ts.source = b
    err = run()
    check("the character itself under From: refused", err and "is this character" in err, err)
    ts.source = a
    err = run(every=True)
    check("Transfer All Changed with nothing sculpted on A: refused",
          err and f"No expression of {a.name} was changed" in err, err)
    cut = read_dna(head_path)
    cut.meshes[0].faces = cut.meshes[0].faces[1:]
    check("a source whose head has another topology is refused", "another topology" in ET._mismatch(
        a, cut, dna(b), mi) and ET._mismatch(a, dna(a), dna(b), mi) == "")

    # --- sculpts on A: mouthCornerPullL's shape and jawOpen's, larger
    d = dna(a)
    for name, by in (("mouthCornerPullL", 2.0), ("jawOpen", 1.5)):
        chs = X.channels_for(d, control(a, name))
        for t in d.meshes[0].blend_shapes:
            if t.channel in chs:
                t.deltas = t.deltas * by
    pose_ui._write_working_copies([(a, "head")])
    check("A's sculpts are in its working copy", rig.head_dna_path(a) != head_path)

    # --- Transfer the selected one, the joints along
    ts.adapt, ts.strength, ts.joints = TR.TURN_SCALE, 1.0, True
    smile, jaw = control(b, "mouthCornerPullL"), control(b, "jawOpen")
    b_joints = {k: v.copy() for k, v in E.joint_column(dna(b), smile).items()}
    src_n = posed(dna(a), 0, {})
    want = TR.transfer(surface, src_n, movement(a, "mouthCornerPullL"), posed(dna(b), 0, {}))
    pick("mouthCornerPullL")
    err = run()
    got = movement(b, "mouthCornerPullL")
    check("Transfer: B moves in mouthCornerPullL as A's movement fitted to its wider face (within 0.01 mm)",
          err is None and np.abs(got - want).max() < 1e-3, f"{err} {np.abs(got - want).max():.2e} cm")
    ratio = TR.size_ratio(np.asarray(dna(a).meshes[0].positions), np.asarray(dna(b).meshes[0].positions))
    a_joints = E.joint_column(dna(a), control(a, "mouthCornerPullL"))
    now = E.joint_column(dna(b), smile)
    none = np.zeros(9)
    used = [j for j in set(a_joints) | set(now) if np.abs(a_joints.get(j, none)).max() > 1e-6]
    check("Copy Joints: B's joints move as A's, their translations scaled to B's size",
          used and all(np.allclose(now.get(j, none)[:3], a_joints.get(j, none)[:3] * ratio, atol=1e-5)
                       and np.allclose(now.get(j, none)[3:], a_joints.get(j, none)[3:], atol=1e-5)
                       for j in set(a_joints) | set(now)), f"{len(used)} joints, ratio {ratio:.3f}")
    moved = np.linalg.norm(want, axis=1) > 1e-3
    check("the smile pulls further on the wider face than on A's, and not as far as 1.2 times",
          1.0 < np.median(np.linalg.norm(got[moved], axis=1) / np.linalg.norm(movement(a, "mouthCornerPullL")[moved],
                                                                                   axis=1)) < 1.2)
    check("the face is back at rest, the list B's", head.data.shape_keys is not None
          and st.armature == b and len(st.expressions) == len(X.expression_graph(dna(b))))

    # --- joints kept, and As Is
    ts.joints, ts.adapt = False, TR.AS_IS
    before = {k: v.copy() for k, v in E.joint_column(dna(b), jaw).items()}
    pick("jawOpen")
    err = run()
    after = E.joint_column(dna(b), jaw)
    check("Copy Joints off: B's joints stay as they were", err is None and sorted(after) == sorted(before)
          and all(np.allclose(after[j], before[j]) for j in before), err or "")
    gap = np.abs(movement(b, "jawOpen") - movement(a, "jawOpen")).max()
    check("As Is: B moves in jawOpen exactly as A does (within 0.01 mm)", gap < 1e-3, f"{gap:.2e} cm")

    # --- the combinations: kept as they were, the copied joints' part too
    d = dna(a)
    for n, by in (("jawOpen", 1.3), ("mouthCornerPullL", 0.7)):
        c = control(a, n)
        E.set_joint_column(d, c, {j: v * by for j, v in E.joint_column(d, c).items()})
    pose_ui._write_working_copies([(a, "head")])
    ts.adapt = TR.TURN_SCALE

    def combined(name):
        """The points of B in every pose of `name` with one or two others that has a corrective raw controls pose."""
        d, graph = dna(b), X.expression_graph(dna(b))
        c, raw, logic = control(b, name), d.definition.raw_control_names, RigLogic(d)
        out = {}
        for e in graph.values():
            ins = X.raw_inputs(graph, e.control, len(raw)) if e.is_psd else None
            if ins and c in ins:
                out[e.name] = posed(d, 0, {raw[i]: 1.0 for i in ins}, logic).astype(np.float32)
        return out

    def apart(x, y):
        """(the furthest a pose moved, in mm, its name)."""
        return max((float(np.linalg.norm(x[n] - y[n], axis=1).max()) * 10, n) for n in x)
    for name in ("jawOpen", "mouthCornerPullL"):
        for ts.joints in (True, False):
            pick(name)
            ts.strength = 1.0 if ts.joints else 0.8
            was, alone = combined(name), movement(b, name)
            cols = {k: v.copy() for k, v in E.joint_column(dna(b), control(b, name)).items()}
            err = run()
            mm, where = apart(was, combined(name))
            new = E.joint_column(dna(b), control(b, name))
            check(f"Keep Combinations with Copy Joints {'on' if ts.joints else 'off'}: {len(was)} combined poses of "
                  f"{name} stay as they were", err is None and len(was) > 5 and mm < 0.01
                  and np.abs(movement(b, name) - alone).max() > 0.01
                  and bool(X.joint_change(cols, new)) == ts.joints, err or f"{mm:.4f} mm in {where}")
    ts.strength, ts.joints, st.strength = 1.0, True, 0.5
    was, alone = combined("jawOpen"), posed(dna(b), 0, {})
    pick("jawOpen")
    err = run()
    st.strength = 1.0
    check("Propagation Strength 0.5 lets some of it through", err is None and apart(was, combined("jawOpen"))[0] > 0.05,
          err)

    # --- its edit layer: the shape and the joints, faded, merged and removed
    def held(name):
        d, c = dna(b), control(b, name)
        chs = X.channels_for(d, c)
        col = np.zeros((len(d.definition.joint_names), 9))
        for j, v in E.joint_column(d, c).items():
            col[j] = v
        return X.target_delta(d, mi, chs[0]).astype(float), col, posed(d, 0, {f"CTRL_expressions.{name}": 1.0})

    def off(x, y):
        return [float(np.abs(p - q).max()) for p, q in zip(x, y)]
    ts.strength = 0.8                               # B's own joints first, not the source's: a transfer changes them
    d, c = dna(b), control(b, "jawOpen")
    E.set_joint_column(d, c, {j: v * 0.6 for j, v in E.joint_column(d, c).items()})
    pose_ui._write_working_copies([(b, "head")])
    while len(b.mfb_layers):
        L._remove(b, 0)
    ts.joints = True
    old, was = held("jawOpen"), combined("jawOpen")
    pick("jawOpen")
    err = run()
    new = held("jawOpen")
    b.mfb_layer_index = 0
    b.mfb_layers[0].strength = 0.5
    bpy.ops.mfb.layers_apply()
    half = held("jawOpen")
    check("the layer of a transfer at Strength 0.5: half of the shape and of the joint movement", err is None
          and min(off(old, new)) > 0.01 and max(off(half[:2], [(p + q) / 2 for p, q in zip(old[:2], new[:2])])) < 1e-4,
          err or f"{off(old, new)} {off(half, old)}")
    pick("mouthCornerPullL")
    ts.strength = 0.6
    err = run()
    smile_now = held("mouthCornerPullL")
    b.mfb_layer_index = 0
    r = bpy.ops.mfb.layers_merge()
    check("Merge Down keeps both", err is None and r == {"FINISHED"} and len(b.mfb_layers) == 1
          and max(off(held("jawOpen"), half) + off(held("mouthCornerPullL"), smile_now)) == 0)
    b.mfb_layers[0].use = False
    bpy.ops.mfb.layers_apply()
    b.mfb_layers[0].use = True
    bpy.ops.mfb.layers_apply()
    check("... off and on again too", max(off(held("jawOpen"), half) + off(held("mouthCornerPullL"), smile_now)) < 1e-3,
          str(off(held("jawOpen"), half)))
    r = bpy.ops.mfb.layers_delete()
    check("the layer removed: the joints, the shape and the posed face from before the transfer", r == {"FINISHED"}
          and max(off(held("jawOpen"), old)) < 1e-3 and apart(was, combined("jawOpen"))[0] < 0.01,
          str(off(held("jawOpen"), old)))
    d = dna(a)                                      # A as it was, for the checks below
    for n, by in (("jawOpen", 1.3), ("mouthCornerPullL", 0.7)):
        c = control(a, n)
        E.set_joint_column(d, c, {j: v / by for j, v in E.joint_column(d, c).items()})
    pose_ui._write_working_copies([(a, "head")])

    # --- a locked expression, Transfer All Changed, Strength
    pick("jawOpen")
    lock = st.expressions[[e.name for e in st.expressions].index("jawOpen")]
    lock.locked = True
    err = run()
    check("a locked expression on B: refused", err and "jawOpen is locked" in err, err)
    lock = st.expressions[[e.name for e in st.expressions].index("jawOpen")]
    lock.locked = False
    ts.adapt, ts.strength, ts.joints = TR.TURN_SCALE, 0.5, False
    err = run(every=True)
    half = TR.transfer(surface, src_n, movement(a, "jawOpen"), posed(dna(b), 0, {}), strength=0.5)
    check("Transfer All Changed carries both sculpts; Strength 0.5 gives half the fitted movement",
          err is None and np.abs(movement(b, "jawOpen") - half).max() < 1e-3
          and np.abs(movement(b, "mouthCornerPullL") - 0.5 * want).max() < 1e-3, err or "")

    # --- all or nothing
    def snapshot():
        d = dna(b)
        return sorted((t.channel, t.deltas.tobytes()) for t in d.meshes[mi].blend_shapes), \
            {k: v.tobytes() for k, v in E.joint_column(d, smile).items()}
    ts.strength, ts.joints = 1.0, True
    kept = snapshot()

    def fail(*args, **kw):
        raise XU._Refused("the working copy can't be written")
    keep, XU.ex_commit = XU.ex_commit, fail
    try:
        err = run(every=True)
    finally:
        XU.ex_commit = keep
    check("a transfer that fails at the end gives back the shapes and the copied joints",
          err and "can't be written" in err and snapshot() == kept, err)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)

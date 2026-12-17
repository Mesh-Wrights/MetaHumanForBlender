"""Headless test of Mirror Expression (#89) in the Expression Editor.

blender -b --factory-startup --python tests/blender_mirror_test.py -- <template.dna> <out_dir>
"""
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
from mfb.blender import expression_ui as XU, pose_ui  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X, mirror as M  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "mirror_test.blend"))
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, name="X", materials=False))
arm = res["armatures"]["head"]
st = bpy.context.scene.mfb_expr
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def dna():
    return pose_ui.working_dna(arm, "head")


def control(name):
    return next(c for c, e in X.expression_graph(dna()).items() if e.name == name)


def pick(name):
    st.expr_index = [e.name for e in st.expressions].index(name)


def move(name):
    """How far the head moves from its neutral in an expression, in its own space (metres)."""
    graph = X.expression_graph(dna())
    XU._set_raw(arm, {})
    rest = XU._evaluated_coords(ctx, head)
    XU._set_raw(arm, XU._expression_values(arm, graph, control(name)))
    return XU._evaluated_coords(ctx, head) - rest


def shape(name):
    """The expression's blend shape on the head's LOD 0 mesh (DNA units)."""
    chs = X.channels_for(dna(), control(name))
    return X.target_delta(dna(), mi, chs[0]) if chs else None


def still(c):
    """How far the head moves with only the middle inputs of corrective `c` posed (zero for an expression)."""
    graph = X.expression_graph(dna())
    names = dna().definition.raw_control_names
    middle = [i for i in graph[c].inputs if i in graph and M.partner(graph, i) == i] if graph[c].is_psd else []
    XU._set_raw(arm, {})
    rest = XU._evaluated_coords(ctx, head)
    if not middle:
        return np.zeros_like(rest)
    XU._set_raw(arm, {XU.rig.raw_attr_name(names[i]): 1.0 for i in middle})
    return XU._evaluated_coords(ctx, head) - rest


def expected(c, strength):
    """What Mirror should give the partner of `c`: its middle inputs' movement, plus the rest mirrored, `strength`
    times."""
    graph = X.expression_graph(dna())
    j = still(c)
    return j + strength * M.mirrored_shape(move(graph[c].name) - j, table, axis)


def off_mm(a, b):
    return float(np.abs(a - b).max() * 1000)


class Layout:
    """Stands in for a panel layout: records the text of each operator button."""

    def __init__(self, log):
        self.__dict__["log"] = log

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                self.log.append(kw.get("text", args[0] if args else ""))
            return Layout(self.log)
        return call

    def __setattr__(self, name, value):
        self.__dict__[name] = value


def buttons():
    log = []
    XU.MFB_PT_expression.draw(type("P", (), {"layout": Layout(log)})(), ctx)
    return log


try:
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    st.mode = "EXPRESSION"
    head = XU._head_mesh(arm)
    mi = int(head["mfb_mesh_index"])
    table = XU._mirror_table(dna(), mi)
    XU._set_raw(arm, {})
    axis = M.side_axis(XU._evaluated_coords(ctx, head), table)
    check("the head's table pairs every vertex, across its X axis",
          np.array_equal(table[table], np.arange(len(table))) and axis == 0)

    # a sculpt on the left mouth corner: its vertices on the left side lifted 3 mm
    pick("mouthCornerPullL")
    bpy.ops.mfb.expr_sculpt()
    sculpt = next(o for o in ctx.scene.objects if "mfb_sculpt_for" in o)
    co = np.zeros(len(sculpt.data.vertices) * 3, np.float32); sculpt.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    left = co[:, 0] > 0.02
    co[left, 2] += 0.003
    sculpt.data.vertices.foreach_set("co", co.ravel()); sculpt.data.update()
    st.propagation, st.strength = "KEEP", 1.0
    bpy.ops.mfb.expr_apply_sculpt()
    source = move("mouthCornerPullL")

    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    pick("mouthCornerPullL")
    done = bpy.ops.mfb.expr_mirror()
    want = M.mirrored_shape(source, table, axis)
    got = move("mouthCornerPullR")
    check("Mirror: mouthCornerPullR moves as mouthCornerPullL mirrored",
          done == {"FINISHED"} and off_mm(got, want) < 0.05,
          f"largest error {off_mm(got, want):.4f} mm of a {np.abs(want).max() * 1000:.1f} mm move")
    check("the status names both, and the correctives Keep Combinations changed",
          st.status.startswith("Mirrored mouthCornerPullL to mouthCornerPullR; propagated to ")
          and not st.status.startswith("Mirrored mouthCornerPullL to mouthCornerPullR; propagated to 0 "), st.status)
    check("the left side is as it was", off_mm(move("mouthCornerPullL"), source) < 1e-3)

    st.mirror_strength = 0.5
    pick("mouthCornerPullR")                     # the partner selected: the direction says which side is copied
    bpy.ops.mfb.expr_mirror()
    got = move("mouthCornerPullR")
    check("Strength 0.5, with the right side selected: half the mirrored move",
          off_mm(got, 0.5 * want) < 0.05 and "Mirrored mouthCornerPullL to mouthCornerPullR" in st.status,
          f"largest error {off_mm(got, 0.5 * want):.4f} mm")

    st.mirror_direction, st.mirror_strength = "R_TO_L", 1.0
    bpy.ops.mfb.expr_mirror()
    back = move("mouthCornerPullL")
    check("Right to Left: mouthCornerPullL takes the right side's move back", off_mm(back, 0.5 * source) < 0.05
          and "Mirrored mouthCornerPullR to mouthCornerPullL" in st.status,
          f"largest error {off_mm(back, 0.5 * source):.4f} mm")

    # Make Symmetrical: jawOpen with its left half sculpted
    pick("mouthCornerPullL")
    sided = buttons()
    pick("jawOpen")
    check("the panel shows Mirror for an expression on a side, Make Symmetrical for one in the middle",
          "Mirror" in sided and "Make Symmetrical" not in sided and "Make Symmetrical" in buttons()
          and "Mirror All Changed" in sided)
    st.mirror_direction = "L_TO_R"
    bpy.ops.mfb.expr_sculpt()
    sculpt = next(o for o in ctx.scene.objects if "mfb_sculpt_for" in o)
    co = np.zeros(len(sculpt.data.vertices) * 3, np.float32); sculpt.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[co[:, 0] > 0.02, 1] -= 0.002
    sculpt.data.vertices.foreach_set("co", co.ravel()); sculpt.data.update()
    bpy.ops.mfb.expr_apply_sculpt()
    before = move("jawOpen")
    pick("jawOpen")
    done = bpy.ops.mfb.expr_mirror()
    after = move("jawOpen")
    XU._set_raw(arm, {})
    keep = M.side_mask(XU._evaluated_coords(ctx, head), table, axis, 1.0)
    check("Make Symmetrical: jawOpen's left half as it was, its right half the left's mirror",
          done == {"FINISHED"} and off_mm(after[keep], before[keep]) < 0.05
          and off_mm(after, M.mirrored_shape(after, table, axis)) < 0.05 and st.status.startswith("Made jawOpen "),
          f"left half off by {off_mm(after[keep], before[keep]):.4f} mm, "
          f"asymmetry {off_mm(after, M.mirrored_shape(after, table, axis)):.4f} mm")

    # a locked partner is refused, and nothing changes
    st.expressions[[e.name for e in st.expressions].index("mouthCornerPullR")].locked = True
    pick("mouthCornerPullL")
    was = dna()
    keys = {k.name: np.array([v.co for v in k.data]) for k in head.data.shape_keys.key_blocks
            if k.name.startswith("mouthCornerPullR")}
    try:
        done = bpy.ops.mfb.expr_mirror()
    except RuntimeError:
        done = {"CANCELLED"}
    blocks = head.data.shape_keys.key_blocks
    same = all(np.allclose(np.array([v.co for v in blocks[n].data]), k) for n, k in keys.items())
    check("a locked partner is refused, the DNA and the shape keys as they were",
          done == {"CANCELLED"} and dna() is was and same)
    st.expressions[[e.name for e in st.expressions].index("mouthCornerPullR")].locked = False

    # Mirror All Changed: every changed expression on the left goes to the right, correctives included
    graph = X.expression_graph(dna())
    changed = XU._changed_expressions(arm, dna(), mi, graph)
    lefts = [c for c in changed if M.side_of(graph[c].name) == "L" and XU._poseable(arm, graph, c)]
    check("the changed expressions: the left mouth corner, its correctives and jawOpen",
          control("mouthCornerPullL") in changed and control("jawOpen") in changed and len(lefts) > 1,
          f"{len(changed)} changed, {len(lefts)} on the left")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    done = bpy.ops.mfb.expr_mirror(every=True)
    graph = X.expression_graph(dna())
    worst = max(off_mm(move(graph[M.partner(graph, c)].name), expected(c, 1.0)) for c in lefts)
    check("Mirror All Changed: each changed left expression's partner moves as its mirror",
          done == {"FINISHED"} and worst < 0.05 and st.status.startswith(f"Mirrored {len(lefts)} expressions"),
          f"{len(lefts)} expressions, largest error {worst:.4f} mm; {st.status}")

    # Strength 0.9, a partner locked: the locked one stays, the jaw stays fully open in the correctives
    item = st.expressions[[e.name for e in st.expressions].index("mouthCornerPullR")]
    item.locked = True
    held = shape("mouthCornerPullR")
    st.mirror_strength = 0.9
    done = bpy.ops.mfb.expr_mirror(every=True)
    graph = X.expression_graph(dna())
    rest = [c for c in lefts if graph[c].name != "mouthCornerPullL"]
    jaw_only = [control("jawOpen")]
    jawed = [c for c in rest if [i for i in graph[c].inputs if M.partner(graph, i) == i] == jaw_only]
    worst = max(off_mm(move(graph[M.partner(graph, c)].name), expected(c, 0.9)) for c in rest)
    check("Mirror All Changed at Strength 0.9 leaves out the locked partner, and says so in its count",
          done == {"FINISHED"} and np.array_equal(shape("mouthCornerPullR"), held)
          and st.status.startswith(f"Mirrored {len(rest)} expressions"), st.status)
    check("each other partner moves as 0.9 of its mirror, past what its middle inputs move posed alone",
          worst < 0.05, f"{len(rest)} expressions, largest error {worst:.4f} mm")
    jaw = move("jawOpen")
    gap = max(off_mm(move(graph[M.partner(graph, c)].name) - jaw, 0.9 * M.mirrored_shape(move(graph[c].name) - jaw,
                                                                                         table, axis)) for c in jawed)
    check("the jaw opens all the way at Strength 0.9 in the correctives whose only middle input is jawOpen",
          jawed and gap < 0.05,
          f"{len(jawed)} correctives, largest error {gap:.4f} mm")
    item.locked = False

    # nothing to mirror: refused, the working copy not written
    for e in st.expressions:
        e.locked = True
    commits = pose_ui.commits
    try:
        done = bpy.ops.mfb.expr_mirror(every=True)
    except RuntimeError:
        done = {"CANCELLED"}
    check("Mirror All Changed with every partner locked is refused, nothing written",
          done == {"CANCELLED"} and pose_ui.commits == commits)
    for e in st.expressions:
        e.locked = False

    # a batch that fails partway (the working copy can't be written): everything goes back
    def snapshot():
        targets = sorted((t.channel, t.vertex_indices.tobytes(), t.deltas.tobytes())
                         for t in dna().meshes[mi].blend_shapes)
        sums = []
        for k in head.data.shape_keys.key_blocks:
            co = np.zeros(len(k.data) * 3, np.float32); k.data.foreach_get("co", co)
            sums.append((k.name, float(np.abs(co).sum())))
        return targets, sums
    before = snapshot()

    def fail(*a, **kw):                     # refused, so Blender prints no traceback the suite counts
        raise XU._Refused("the working copy can't be written")
    keep_commit, XU.ex_commit = XU.ex_commit, fail
    st.mirror_strength = 0.5
    try:
        try:
            done = bpy.ops.mfb.expr_mirror(every=True)
        except RuntimeError:
            done = {"CANCELLED"}
    finally:
        XU.ex_commit = keep_commit
    check("a batch that fails at the end gives back the DNA and every shape key",
          done == {"CANCELLED"} and snapshot() == before)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)

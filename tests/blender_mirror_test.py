"""Headless test of Mirror Expression (#89) in the Expression Editor.

blender -b --factory-startup --python tests/blender_mirror_test.py -- <template.dna> <out_dir>
"""
import math
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, game_lod as G, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X, mirror as M  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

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


def lock(name, on):
    """Lock or unlock an expression in the list, found anew: an operator that commits rebuilds the list."""
    st.expressions[[e.name for e in st.expressions].index(name)].locked = on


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
    XU._set_raw(arm, {rig.raw_attr_name(names[i]): 1.0 for i in middle})
    return XU._evaluated_coords(ctx, head) - rest


def expected(c, strength):
    """What Mirror should give the partner of `c`: its middle inputs' movement, plus the rest mirrored, `strength`
    times."""
    graph = X.expression_graph(dna())
    j = still(c)
    return j + strength * M.mirrored_shape(move(graph[c].name) - j, table, axis)


def run(op, **kw):
    """Run an operator: None if it finished, else the error it gave (or what it returned)."""
    try:
        done = op(**kw)
    except RuntimeError as exc:
        return str(exc)
    return None if done == {"FINISHED"} else f"returned {done}"


def blend_shapes():
    """The head LOD 0 mesh's blend shapes in the working DNA, as bytes."""
    return sorted((t.channel, t.vertex_indices.tobytes(), t.deltas.tobytes()) for t in dna().meshes[mi].blend_shapes)


def shown():
    """What the face shows: every bone's transforms, the face root's values, the drive mode."""
    return ([np.array(b.matrix_basis).tolist() for b in arm.pose.bones],
            {k: v for k, v in arm.pose.bones[rig.FACE_ROOT].items() if isinstance(v, (int, float))},
            arm.get(rig.PROP_DRIVE))


def nodes_modifier(obj, name):
    """(a Geometry Nodes modifier with an empty group, the group, its input socket, its output socket)"""
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for way in ("INPUT", "OUTPUT"):
        g.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    mod = obj.modifiers.new(name, "NODES")
    mod.node_group = g
    return mod, g, g.nodes.new("NodeGroupInput").outputs[0], g.nodes.new("NodeGroupOutput").inputs[0]


def reverse_modifier(obj):
    """A modifier that numbers the vertices from the last to the first."""
    mod, g, start, end = nodes_modifier(obj, "Reverse")
    sort, index, minus = (g.nodes.new(t) for t in (
        "GeometryNodeSortElements", "GeometryNodeInputIndex", "ShaderNodeMath"))
    sort.domain, minus.operation = "POINT", "MULTIPLY"
    minus.inputs[1].default_value = -1.0
    g.links.new(index.outputs[0], minus.inputs[0])
    g.links.new(minus.outputs[0], sort.inputs["Sort Weight"])
    g.links.new(start, sort.inputs["Geometry"])
    g.links.new(sort.outputs[0], end)
    return mod


def only_when(mod, attr, sign):
    """Show a modifier only when the raw attribute is above (">") or below ("<") 0.5."""
    curve = mod.id_data.driver_add(f'modifiers["{mod.name}"].show_viewport')
    var = curve.driver.variables.new()
    var.name = "v"
    var.targets[0].id = arm
    var.targets[0].data_path = f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]'
    curve.driver.expression = f"v {sign} 0.5"
    return mod


def always_on(mod):
    """Show a modifier through a driver, so that turning it off doesn't last."""
    curve = mod.id_data.driver_add(f'modifiers["{mod.name}"].show_viewport')
    curve.driver.expression = "1"
    return mod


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
    pose_ui.forget_dna(arm, "head")             # as in a reopened file: the list is there, the working DNA not read
    cold = buttons()
    pick("mouthCornerPullL")
    cold_sided = buttons()
    check("with the working DNA not read yet (a reopened file), the panel still shows Make Symmetrical for jawOpen "
          "and Mirror for mouthCornerPullL, and reads no DNA",
          "Make Symmetrical" in cold and "Mirror" not in cold and "Mirror" in cold_sided
          and "Make Symmetrical" not in cold_sided and not pose_ui.has_working_dna(arm, "head"))
    pick("jawOpen")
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
    st.mirror_strength = 0.5                    # for Mirror only: Make Symmetrical copies the whole half
    done = bpy.ops.mfb.expr_mirror()
    st.mirror_strength = 1.0
    after = move("jawOpen")
    XU._set_raw(arm, {})
    keep = M.side_mask(XU._evaluated_coords(ctx, head), table, axis, 1.0)
    check("Make Symmetrical at Strength 0.5: jawOpen's left half as it was, its right half the left's whole mirror",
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

    # a modifier that changes the head only in the source pose: refused, the DNA and the pose as they were
    graph = X.expression_graph(dna())
    source_attr = next(iter(XU._expression_values(arm, graph, control("mouthCornerPullL"))))
    jaw_attr = next(iter(XU._expression_values(arm, graph, control("jawOpen"))))
    pick("mouthCornerPullL")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    for label, add, said in (("reorders its vertices", reverse_modifier, "vertex order"),
                             ("subdivides it", lambda o: o.modifiers.new("Subsurf", "SUBSURF"), "vertex count")):
        XU._set_raw(arm, {jaw_attr: 0.3})       # a pose of the user's, to be given back
        pose, data = shown(), blend_shapes()
        mod = only_when(add(head), source_attr, ">")
        mod_name = mod.name
        err = run(bpy.ops.mfb.expr_mirror)
        head.driver_remove(f'modifiers["{mod_name}"].show_viewport')
        head.modifiers.remove(mod)
        check(f"Mirror: a modifier that {label} only in the source's pose is refused, the DNA and the pose kept",
              err is not None and f"changes its {said} in mouthCornerPullL" in err and blend_shapes() == data
              and shown() == pose, err or "ran")

    # any failure while the poses are measured gives the pose back
    XU._set_raw(arm, {jaw_attr: 0.3})
    pose, data = shown(), blend_shapes()
    keep_mirror = M.mirrored_shape

    def broken(*a, **kw):
        raise ValueError("broken")
    class Direct:                               # the operator run directly: its error reaches the test, unprinted
        every = False

        def report(self, kind, text):
            pass
    M.mirrored_shape = broken
    try:
        XU.MFB_OT_expr_mirror.execute(Direct(), ctx)
        err = None
    except ValueError as exc:
        err = str(exc)
    finally:
        M.mirrored_shape = keep_mirror
    check("Mirror: an error while the poses are measured gives the pose back, nothing written",
          err is not None and "broken" in err and blend_shapes() == data and shown() == pose, err or "ran")

    # a turned head: refused, and nothing changes; at rest the face is well within the limit
    XU._set_raw(arm, {})
    rest_off = XU._off_rest_mm(arm, dna(), head, XU._evaluated_coords(ctx, head))
    check("at rest, with every expression at 0, the face is on its rest shape", rest_off < XU.AT_REST_MM / 10,
          f"{rest_off:.6f} mm off")
    turned = arm.pose.bones["head"]
    turned.rotation_mode = "XYZ"
    turned.rotation_euler = (0.0, 0.0, math.radians(30))
    ctx.view_layer.update()
    pose, data = shown(), blend_shapes()
    err = run(bpy.ops.mfb.expr_mirror)
    check("Mirror with the head turned is refused, says how to put it back, the DNA and the pose kept",
          err is not None and "isn't at rest" in err and "Clear Transform" in err and blend_shapes() == data
          and shown() == pose, err or "ran")
    turned.rotation_euler = (0.0, 0.0, 0.0)
    ctx.view_layer.update()

    # a modifier that only moves the head's vertices (here 2 mm up) is no turned head: Mirror turns it off while it works
    lift = head.modifiers.new("Lift", "DISPLACE")
    lift.direction, lift.strength, lift.mid_level = "Z", 0.002, 0.0
    pick("mouthCornerPullL")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    err = run(bpy.ops.mfb.expr_mirror)
    want = M.mirrored_shape(move("mouthCornerPullL"), table, axis)
    got = move("mouthCornerPullR")
    XU._set_raw(arm, {})
    lifted = off_mm(XU._evaluated_coords(ctx, head), XU._basis_coords(head))
    still_on = lift.show_viewport
    head.modifiers.remove(lift)
    check("Mirror with a Displace modifier on the head isn't refused as a turned head, the partner is the mirror, and "
          "the modifier is still on", err is None and off_mm(got, want) < 0.05 and lifted > 1.5 and still_on,
          err or f"largest error {off_mm(got, want):.4f} mm, the head lifted {lifted:.2f} mm")

    # the head's Armature modifier off: its joints don't move it, so nothing is measured; refused, nothing changes
    skin = next(m for m in head.modifiers if m.type == "ARMATURE")
    XU._set_raw(arm, {jaw_attr: 0.3})
    pose, data, commits = shown(), blend_shapes(), pose_ui.commits
    skin.show_viewport = False
    try:
        err = run(bpy.ops.mfb.expr_mirror)
        err_all = run(bpy.ops.mfb.expr_mirror, every=True)
    finally:
        skin.show_viewport = True
    check("Mirror and Mirror All Changed with the head's Armature modifier off are refused, the DNA and the pose kept",
          err is not None and "doesn't follow the joints" in err and err_all is not None
          and "doesn't follow the joints" in err_all and blend_shapes() == data and pose_ui.commits == commits
          and shown() == pose, f"{err} / {err_all}")

    # the Armature modifier on, but not skinning as the DNA does, or not alone: refused, nothing changes
    group = head.vertex_groups[0].name
    for label, attr, value in (("Bone Envelopes", "use_bone_envelopes", True),
                               ("Multi Modifier", "use_multi_modifier", True),
                               (f"the vertex group {group} as a mask", "vertex_group", group)):
        XU._set_raw(arm, {jaw_attr: 0.3})
        pose, data, commits = shown(), blend_shapes(), pose_ui.commits
        was_value = getattr(skin, attr)
        setattr(skin, attr, value)
        try:
            err = run(bpy.ops.mfb.expr_mirror)
        finally:
            setattr(skin, attr, was_value)
        check(f"Mirror with the Armature modifier using {label} is refused, the DNA and the pose kept",
              err is not None and "doesn't follow the joints" in err and label in err and blend_shapes() == data
              and pose_ui.commits == commits and shown() == pose, err or "ran")
    second = head.modifiers.new("Second", "ARMATURE")
    second.object = arm
    XU._set_raw(arm, {jaw_attr: 0.3})
    pose, data, commits = shown(), blend_shapes(), pose_ui.commits
    try:
        err = run(bpy.ops.mfb.expr_mirror)
    finally:
        head.modifiers.remove(second)
    check("Mirror with a second Armature modifier on is refused, the DNA and the pose kept",
          err is not None and "2 Armature modifiers" in err and blend_shapes() == data
          and pose_ui.commits == commits and shown() == pose, err or "ran")

    # a driver that turns the Armature modifier off in the partner's pose only: refused there, everything given back
    dest_attr = next(iter(XU._expression_values(arm, X.expression_graph(dna()), control("mouthCornerPullR"))))
    XU._set_raw(arm, {jaw_attr: 0.3})
    pose, data, commits = shown(), blend_shapes(), pose_ui.commits
    only_when(skin, dest_attr, "<")
    try:
        err = run(bpy.ops.mfb.expr_mirror)
    finally:
        head.driver_remove(f'modifiers["{skin.name}"].show_viewport')
        skin.show_viewport = True
        ctx.view_layer.update()
    check("Mirror with the Armature modifier off in mouthCornerPullR's pose only is refused there, the DNA and the "
          "pose kept", err is not None and "doesn't follow the joints" in err and "in mouthCornerPullR" in err
          and blend_shapes() == data and pose_ui.commits == commits and shown() == pose, err or "ran")

    # a head the view layer doesn't evaluate: every pose would be its original mesh; refused, nothing changes
    def layer_of(coll, at=None):
        at = at or ctx.view_layer.layer_collection
        if at.collection == coll:
            return at
        return next((found for c in at.children if (found := layer_of(coll, c)) is not None), None)
    holder = layer_of(head.users_collection[0])
    for label, attr, owner in (("disabled in viewports", "hide_viewport", head), ("in an excluded collection",
                                                                                "exclude", holder)):
        XU._set_raw(arm, {jaw_attr: 0.3})
        pose, data, commits = shown(), blend_shapes(), pose_ui.commits
        setattr(owner, attr, True)
        try:
            err = run(bpy.ops.mfb.expr_mirror)
        finally:
            setattr(owner, attr, False)
            ctx.view_layer.update()
        check(f"Mirror with the head {label} is refused, says what to turn back on, the DNA and the pose kept",
              err is not None and "view layer" in err and blend_shapes() == data and pose_ui.commits == commits
              and shown() == pose, err or "ran")

    # a modifier whose movement depends on the shape (here one that doubles every height, as a Lattice can): Mirror
    # turns it off while it works, so the partner gets the DNA's mirror, not the modifier applied twice
    stretch, g, start, end = nodes_modifier(head, "Stretch")
    put, where, split, offset = (g.nodes.new(t) for t in (
        "GeometryNodeSetPosition", "GeometryNodeInputPosition", "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ"))
    g.links.new(where.outputs[0], split.inputs[0])
    g.links.new(split.outputs["Z"], offset.inputs["Z"])
    g.links.new(offset.outputs[0], put.inputs["Offset"])
    g.links.new(start, put.inputs["Geometry"])
    g.links.new(put.outputs["Geometry"], end)
    pick("mouthCornerPullL")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 0.5
    err = run(bpy.ops.mfb.expr_mirror)
    st.mirror_strength = 1.0
    still_on = stretch.show_viewport
    head.modifiers.remove(stretch)
    bpy.data.node_groups.remove(g)
    want = 0.5 * M.mirrored_shape(move("mouthCornerPullL"), table, axis)
    got = move("mouthCornerPullR")
    check("Mirror at Strength 0.5 with a modifier that doubles every height on: the partner is half the DNA's mirror, "
          "and the modifier is still on", err is None and off_mm(got, want) < 0.05 and still_on,
          err or f"largest error {off_mm(got, want):.4f} mm of a {np.abs(want).max() * 1000:.1f} mm move")

    # the Basis pinned (Shape Key Lock): the head would show no shape in any pose. Mirror turns the lock off while it
    # works, so the partner is the DNA's mirror, the same however often Mirror runs, and the lock is on again after
    head.active_shape_key_index = 0
    head.show_only_shape_key = True
    pick("mouthCornerPullL")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 0.5
    err = run(bpy.ops.mfb.expr_mirror) or run(bpy.ops.mfb.expr_mirror)
    st.mirror_strength = 1.0
    pinned = head.show_only_shape_key
    head.show_only_shape_key = False
    want = 0.5 * M.mirrored_shape(move("mouthCornerPullL"), table, axis)
    got = move("mouthCornerPullR")
    check("Mirror run twice at Strength 0.5 with the Basis pinned (Shape Key Lock): the partner is half the DNA's "
          "mirror, and the lock is on again", err is None and off_mm(got, want) < 0.05 and pinned,
          err or f"largest error {off_mm(got, want):.4f} mm of a {np.abs(want).max() * 1000:.1f} mm move")

    # what Mirror can't turn off: a modifier a driver keeps on (a Corrective Smooth, which changes nothing at rest) or
    # turns on in the source's pose (a Displace), a muted shape key, one edited outside the Expression Editor. The head
    # doesn't move as its DNA does there: refused, saying why, the DNA and the pose kept
    XU._set_raw(arm, XU._expression_values(arm, X.expression_graph(dna()), control("mouthCornerPullL")))
    used = next(kb for kb in head.data.shape_keys.key_blocks[1:] if kb.value > 0.1)
    used_co = np.zeros(len(used.data) * 3, np.float32)
    used.data.foreach_get("co", used_co)

    def edit_used():
        co = used_co.reshape(-1, 3).copy()
        co[:, 2] += 0.001
        used.data.foreach_set("co", co.ravel())
        head.data.update()

    def lift_there(o):
        lift = o.modifiers.new("Lift", "DISPLACE")
        lift.direction, lift.strength, lift.mid_level = "Z", 0.002, 0.0
        return only_when(lift, source_attr, ">")
    for label, spoil, said in (
            ("a Corrective Smooth a driver keeps on", lambda: always_on(head.modifiers.new("Smooth",
                                                                                         "CORRECTIVE_SMOOTH")),
             "its modifier Smooth is on there"),
            ("a Displace a driver turns on in the source's pose", lambda: lift_there(head),
             "its modifier Lift is on there"),
            (f"the shape key {used.name} muted", lambda: setattr(used, "mute", True),
             f"its shape key {used.name} is muted"),
            (f"the shape key {used.name} edited outside the Expression Editor", edit_used, "shape keys, or a driver on "
                                                                                           "them, aren't the DNA's")):
        XU._set_raw(arm, {jaw_attr: 0.3})
        pose, data, commits = shown(), blend_shapes(), pose_ui.commits
        mod = spoil()
        try:
            err = run(bpy.ops.mfb.expr_mirror)
        finally:
            used.mute = False
            used.data.foreach_set("co", used_co)
            head.data.update()
            if mod is not None:
                head.driver_remove(f'modifiers["{mod.name}"].show_viewport')
                head.modifiers.remove(mod)
            ctx.view_layer.update()
        check(f"Mirror with {label} is refused in mouthCornerPullL, says why, the DNA and the pose kept",
              err is not None and "doesn't move as its DNA does in mouthCornerPullL" in err and said in err
              and blend_shapes() == data and pose_ui.commits == commits and shown() == pose, err or "ran")

    # Sculpt Expression with the Armature modifier off in that expression's pose only: refused, no sculpt mesh
    XU._set_raw(arm, {jaw_attr: 0.3})
    pose = shown()
    sculpts = {o.name for o in ctx.scene.objects if "mfb_sculpt_for" in o}
    only_when(skin, source_attr, "<")
    pick("mouthCornerPullL")
    try:
        err = run(bpy.ops.mfb.expr_sculpt)
    finally:
        head.driver_remove(f'modifiers["{skin.name}"].show_viewport')
        skin.show_viewport = True
        ctx.view_layer.update()
    check("Sculpt Expression with the Armature modifier off in mouthCornerPullL's pose only is refused there, no "
          "sculpt mesh made, the pose kept", err is not None and "doesn't follow the joints" in err
          and "in mouthCornerPullL" in err and {o.name for o in ctx.scene.objects if "mfb_sculpt_for" in o} == sculpts
          and shown() == pose and not head.hide_get(), err or "ran")

    # the vertex table follows each mesh's own numbering, not its name and counts
    def grid_mesh(order):
        """A 9 x 5 grid of quads, its vertices numbered in `order`; (DNA-like, the mirror of each vertex)."""
        idx, pts = {}, []
        for j in range(5):
            for i in range(-4, 5):
                idx[i, j] = len(pts); pts.append((float(i), float(j), 0.0))
        new = np.empty(len(pts), np.int64); new[order] = np.arange(len(pts))
        faces = [new[[idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]]]
                 for j in range(4) for i in range(-4, 4)]
        positions = np.empty((len(pts), 3)); positions[new] = pts
        truth = np.empty(len(pts), np.int64)
        for (i, j), v in idx.items():
            truth[new[v]] = new[idx[-i, j]]
        mesh = SimpleNamespace(faces=faces, layout_positions=np.arange(len(pts)), positions=positions)
        return SimpleNamespace(meshes=[mesh], definition=SimpleNamespace(mesh_names=["head_lod0_mesh"])), truth
    one, truth_one = grid_mesh(np.arange(45))
    two, truth_two = grid_mesh(np.random.default_rng(89).permutation(45))
    check("two meshes of one name and size, numbered differently, each get their own table",
          np.array_equal(XU._mirror_table(one, 0), truth_one) and np.array_equal(XU._mirror_table(two, 0), truth_two)
          and not np.array_equal(truth_one, truth_two))

    # the DNA the head was assembled from is gone: Mirror All Changed says so, and changes nothing
    original = pose_ui.ORIGINAL_PROP.format(kind="head")
    recorded = arm.get(original)
    arm[original] = str(out / "gone.dna")
    data = blend_shapes()
    err = run(bpy.ops.mfb.expr_mirror, every=True)
    arm[original] = recorded
    check("Mirror All Changed with the original DNA gone is refused, says where it goes, nothing written",
          recorded is not None and err is not None and "Can't read the DNA" in err and "gone.dna" in err
          and blend_shapes() == data, err or "ran")

    # the original without its behaviour layer: refused the same way, no working copy written
    partial = read_dna(recorded)                # the file without its bhvr layer
    partial.behavior = None
    partial.layer_order = [(lid, ver) for lid, ver in partial.layer_order if lid != "bhvr"]
    write_dna(partial, out / "no_behaviour.dna")
    arm[original] = str(out / "no_behaviour.dna")
    data, commits, working = blend_shapes(), pose_ui.commits, arm[pose_ui.KIND_PROP["head"]]
    err = run(bpy.ops.mfb.expr_mirror, every=True)
    arm[original] = recorded
    check("Mirror All Changed with an original DNA lacking its behaviour is refused, no working copy written",
          read_dna(out / "no_behaviour.dna").behavior is None and err is not None and "Can't read the DNA" in err
          and blend_shapes() == data and pose_ui.commits == commits
          and arm[pose_ui.KIND_PROP["head"]] == working, err or "ran")

    # the original damaged in a blend shape of the head: refused the same way, as unreadable
    def past_last(t):
        t.vertex_indices = np.array(t.vertex_indices, np.uint32)
        t.vertex_indices[0] = len(damaged.meshes[mi].positions) + 10

    def one_delta(t):
        t.deltas = np.array(t.deltas[:1])

    def no_vertex(t):
        t.vertex_indices = np.zeros(0, np.uint32)
    for label, spoil in (("a vertex past the mesh's last", past_last), ("one delta for several vertices", one_delta),
                         ("deltas and no vertex", no_vertex)):
        damaged = read_dna(recorded)
        b = damaged.behavior
        read = {int(o) for o in b.blend_shape_outputs[:int(b.blend_shape_lods[0])]}
        spoil(next(t for t in damaged.meshes[mi].blend_shapes if int(t.channel) in read and len(t.vertex_indices) > 1))
        write_dna(damaged, out / "damaged.dna")
        arm[original] = str(out / "damaged.dna")
        data, commits = blend_shapes(), pose_ui.commits
        err = run(bpy.ops.mfb.expr_mirror, every=True)
        arm[original] = recorded
        check(f"Mirror All Changed with a damaged original (a blend shape with {label}) is refused as unreadable, "
              f"nothing written", err is not None and "Can't read the DNA" in err and blend_shapes() == data
              and pose_ui.commits == commits, err or "ran")

    # an expression sculpted and given back as it was: a channel added, with no shape; not a change to mirror
    graph = X.expression_graph(dna())
    bare = next(c for c, e in graph.items() if not e.is_psd and M.side_of(e.name) == "L" and XU._poseable(arm, graph, c)
                and not X.channels_for(dna(), c) and M.partner(graph, c) not in (None, c)
                and not X.channels_for(dna(), M.partner(graph, c)))
    bare, twin = graph[bare].name, graph[M.partner(graph, bare)].name
    pick(bare)
    bpy.ops.mfb.expr_sculpt()
    bpy.ops.mfb.expr_apply_sculpt()             # the sculpt mesh as it was made: it moves nothing
    check(f"{bare} sculpted and given back has a channel, and no shape on the head",
          X.channels_for(dna(), control(bare)) and not np.abs(shape(bare)).max() > 1e-5)

    # Mirror All Changed: every changed expression on the left goes to the right, correctives included
    graph = X.expression_graph(dna())
    changed = XU._changed_expressions(arm, dna(), mi, graph)
    lefts = [c for c in changed if M.side_of(graph[c].name) == "L" and XU._poseable(arm, graph, c)]
    check("the changed expressions: the left mouth corner, its correctives and jawOpen; not the one given back",
          control("mouthCornerPullL") in changed and control("jawOpen") in changed and len(lefts) > 1
          and control(bare) not in changed, f"{len(changed)} changed, {len(lefts)} on the left")
    st.mirror_direction, st.mirror_strength = "L_TO_R", 1.0
    done = bpy.ops.mfb.expr_mirror(every=True)
    graph = X.expression_graph(dna())
    worst = max(off_mm(move(graph[M.partner(graph, c)].name), expected(c, 1.0)) for c in lefts)
    check("Mirror All Changed: each changed left expression's partner moves as its mirror",
          done == {"FINISHED"} and worst < 0.05 and st.status.startswith(f"Mirrored {len(lefts)} expressions"),
          f"{len(lefts)} expressions, largest error {worst:.4f} mm; {st.status}")
    check(f"Mirror All Changed leaves {twin}, the partner of the one given back, as it was (no channel)",
          not X.channels_for(dna(), control(twin)))

    # Strength 0.9, a partner locked: the locked one stays, the jaw stays fully open in the correctives
    lock("mouthCornerPullR", True)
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
    lock("mouthCornerPullR", False)          # looked up again: Mirror rebuilt the list, the old item is gone

    # nothing to mirror: refused, the working copy not written
    for e in st.expressions:
        e.locked = True
    commits = pose_ui.commits
    st.game_lod = 1
    bpy.ops.mfb.expr_game_lod_preview()
    previewing = G.previewing(arm)
    try:
        done = bpy.ops.mfb.expr_mirror(every=True)
    except RuntimeError:
        done = {"CANCELLED"}
    check("Mirror All Changed with every partner locked is refused, nothing written, the game LOD preview still on",
          done == {"CANCELLED"} and pose_ui.commits == commits and previewing and G.previewing(arm))
    if G.previewing(arm):
        bpy.ops.mfb.expr_game_lod_preview()     # ends it
    st.game_lod = 0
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

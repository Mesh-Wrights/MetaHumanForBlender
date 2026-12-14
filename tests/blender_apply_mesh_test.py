"""Headless test: expression shapes and the neutral taken from meshes the Expression Editor didn't make.

blender -b --factory-startup --python tests/blender_apply_mesh_test.py -- <head.dna> <out_dir> [<body.dna>]

Six copies of the same head, assembled in one file at the same place:
- A: Sculpt Expression and Apply Sculpt on jawOpen; B: Apply From Mesh with a copy of A's sculpt mesh. B's DNA must
  be A's (same deltas, same propagated channels). Meshes and states B can't use are refused with its DNA unchanged;
  Neutral From Mesh then reshapes B's neutral, LOD 0 and lower LOD shape keys keeping their offsets.
- C/D (Carry Into Combinations) and E/F (Keep Combinations): Apply Collection with jawOpen, a corrective that
  combines it, and a two-way corrective with a three-way one that contains it, listed in opposite orders. The DNA
  must be the same, and each mesh must show in its expression. Duplicates, a wrong vertex count and a failure half
  way leave everything as it was; locked, unnamed and joint-posed expressions are skipped and reported.
- D, moved, turned and scaled: an exact copy of the posed head, alone or parented to the armature, and Sculpt
  Expression then Apply Sculpt with no edit, all add nothing.
- Vertex order (#73): each tool refuses a mesh with the head's vertex count in another order (the source, the sculpt
  mesh, the head, a lower LOD; stored that way, or by a modifier), and nothing changes, a running game LOD preview
  and the pose of G, a head without a face board, included, nor that of H, with a body (given <body.dna>). A
  triangulated source is taken as the original; a mesh with points only is taken too, with a warning.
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
from mfb.blender import expression_ui as XU, game_lod as G, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X, topology as T  # noqa: E402

head_path, out, *body_path = sys.argv[sys.argv.index("--") + 1:][:3]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))    # the .blend and working copies: this run's
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "apply_mesh_test.blend"))
mfb.register()
ctx = bpy.context
st = ctx.scene.mfb_expr
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def select(arm, expression=None):
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    if expression is not None:
        st.expr_index = [e.name for e in st.expressions].index(expression)


def run(op, **kw):
    """Run an operator: None if it finished, else the error it gave (or what it returned)."""
    try:
        done = op(**kw)
    except RuntimeError as exc:
        return str(exc)
    return None if done == {"FINISHED"} else f"returned {done}"


def head_of(arm):
    return XU._head_mesh(arm)


def shapes(arm, controls):
    """{control: [delta of each of its channels on the head LOD 0 mesh]}"""
    dna = XU._dna(arm)
    mi = int(head_of(arm)["mfb_mesh_index"])
    return {c: [X.target_delta(dna, mi, ch).copy() for ch in X.channels_for(dna, c)] for c in controls}


def same(a, b, atol=1e-6):
    return a.keys() == b.keys() and all(len(a[c]) == len(b[c]) and all(np.allclose(x, y, atol=atol)
                                                                         for x, y in zip(a[c], b[c])) for c in a)


def biggest(a, b):
    """The largest difference between two shapes() results with the same channels."""
    return max((np.abs(x - y).max() for c in a for x, y in zip(a[c], b[c])), default=0.0)


def channel_count(arm):
    return len(XU._dna(arm).definition.blend_shape_channel_names)


def keys_of(obj):
    """{shape key name: its points}"""
    out = {}
    for kb in obj.data.shape_keys.key_blocks if obj.data.shape_keys else []:
        co = np.zeros(len(kb.data) * 3, np.float32)
        kb.data.foreach_get("co", co)
        out[kb.name] = co
    return out


def same_keys(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def posed(arm, expression):
    """The head of `arm` in an expression, in world space."""
    select(arm, expression)
    bpy.ops.mfb.expr_preview()
    head = head_of(arm)
    return XU._world(head, XU._evaluated_coords(ctx, head))


def mesh_like(arm, name, coords, coll=None):
    """A copy of the head's mesh (no shape keys) at world `coords`, its object at the origin."""
    obj = bpy.data.objects.new(name, head_of(arm).data.copy())
    obj.shape_key_clear()
    obj.data.vertices.foreach_set("co", np.asarray(coords, np.float32).ravel())
    obj.data.update()
    (coll or ctx.scene.collection).objects.link(obj)
    return obj


def reordered(me, order):
    """A copy of a mesh, without shape keys, with the same shape: vertex i is now number order[i]."""
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    new = np.empty((len(order), 3), np.float32)
    new[order] = co.reshape(-1, 3)
    out = bpy.data.meshes.new(me.name)
    out.from_pydata(new.tolist(), [], [order[list(p.vertices)].tolist() for p in me.polygons])
    return out


def swapped(me):
    """The order in which two vertices of a mesh, far apart, are exchanged."""
    order = np.arange(len(me.vertices))
    order[[0, len(order) // 2]] = order[[len(order) // 2, 0]]
    return order


def points_only(me):
    out = bpy.data.meshes.new(me.name)
    out.from_pydata([tuple(v.co) for v in me.vertices], [], [])
    return out


def nodes_modifier(obj, name):
    """(a Geometry Nodes modifier with an empty group, the group, its input socket, its output socket)"""
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for way in ("INPUT", "OUTPUT"):
        g.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    mod = obj.modifiers.new(name, "NODES")
    mod.node_group = g
    return mod, g, g.nodes.new("NodeGroupInput").outputs[0], g.nodes.new("NodeGroupOutput").inputs[0]


def points_modifier(obj):
    """A modifier that leaves the vertices alone, without edges or faces."""
    mod, g, start, end = nodes_modifier(obj, "Points")
    delete = g.nodes.new("GeometryNodeDeleteGeometry")
    delete.domain, delete.mode = "EDGE", "EDGE_FACE"
    g.links.new(start, delete.inputs["Geometry"])
    g.links.new(delete.outputs[0], end)
    return mod


def only_when(mod, attr, sign):
    """Show a modifier only when the raw attribute is above (">") or below ("<") 0.5."""
    arm = mod.id_data.parent
    curve = mod.id_data.driver_add(f'modifiers["{mod.name}"].show_viewport')
    var = curve.driver.variables.new()
    var.name = "v"
    var.targets[0].id = arm
    var.targets[0].data_path = f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]'
    curve.driver.expression = f"v {sign} 0.5"
    return mod


def shown(arm):
    """What the character's face shows: every bone's transforms and every mesh's shape weights and wrinkle values."""
    return ([np.array(b.matrix_basis).tolist() for b in arm.pose.bones],
            {o.name: [k.value for k in o.data.shape_keys.key_blocks] for o in arm.children
             if o.type == "MESH" and o.data.shape_keys},
            [{k: o[k] for k in o.keys() if k.startswith("wm_")} for o in arm.children if o.type == "MESH"],
            {k: v for k, v in arm.pose.bones[rig.FACE_ROOT].items() if isinstance(v, (int, float))})


def coords(me):
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    return co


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


class Op:
    """Stands in for an operator, to read the warnings of one that finishes."""
    def __init__(self, cls):
        self.cls, self.reports = cls, []

    def report(self, kind, text):
        self.reports.append((set(kind), text))

    def run(self):
        done = self.cls.execute(self, ctx)
        return done, [t for k, t in self.reports if "WARNING" in k]


def nudged(coords, mm):
    """The lower quarter of the face moved forward (-Y) by `mm`."""
    co = np.array(coords, np.float64)
    co[co[:, 2] < np.percentile(co[:, 2], 25), 1] -= mm / 1000
    return co


try:
    # --- the pure parts: order, raw inputs, names
    g = {0: X.Expression(0, "b"), 1: X.Expression(1, "a"), 2: X.Expression(2, "c"),
         5: X.Expression(5, "a+b", [1, 0], True), 6: X.Expression(6, "a+b+c", [1, 0, 2], True),
         7: X.Expression(7, "ab+c", [5, 2], True), 8: X.Expression(8, "pose9+a", [9, 1], True)}
    check("apply_order: expressions, then two-way correctives, then those containing them",
          X.apply_order(g, [7, 6, 5, 0, 1], 3) == [1, 0, 5, 6, 7], str(X.apply_order(g, [7, 6, 5, 0, 1], 3)))
    check("raw_inputs: a corrective's raw inputs; none for one reading another corrective or a joint pose",
          X.raw_inputs(g, 6, 3) == {0, 1, 2} and X.raw_inputs(g, 7, 3) is None and X.raw_inputs(g, 8, 3) is None)

    arms = {k: assemble(AssembleOptions(head_dna=head_path, name=k, materials=False,
                                         lods={0, 1} if k == "B" else {0}))["armatures"]["head"]
            for k in "ABCDEF"}
    check("the six heads stand at the same place",
          all(np.allclose(np.array(head_of(arms[k]).matrix_world), np.array(head_of(arms["A"]).matrix_world))
              and np.allclose(np.array(arms[k].matrix_world), np.array(arms["A"].matrix_world)) for k in "BCDEF"))
    select(arms["A"])
    graph = X.expression_graph(XU._dna(arms["A"]))
    raw_count = len(XU._dna(arms["A"]).definition.raw_control_names)
    by_name = {e.name: c for c, e in graph.items()}
    jaw = by_name["jawOpen"]
    down = X.downstream(graph, jaw)
    combo = min(down, key=lambda c: len(graph[c].name))           # a corrective of jawOpen
    sets = {c: frozenset(X.raw_inputs(graph, c, raw_count) or ()) for c, e in graph.items() if e.is_psd}
    # a two-way corrective inside a three-way one, whose name sorts after it: only the order by raw controls puts
    # the two-way one first
    two, three = next((p, q) for q in sets for p in sets if len(sets[q]) == 3 and len(sets[p]) == 2
                      and sets[p] < sets[q] and jaw not in sets[q] and graph[p].name > graph[q].name)
    joint_posed = next((c for c in sets if X.raw_inputs(graph, c, raw_count) is None), None)
    watched = sorted({jaw, *down, two, three})
    print(f"corrective pair: {graph[two].name} in {graph[three].name}; joint-posed: "
          f"{graph[joint_posed].name if joint_posed is not None else 'none'}")

    names = {"x" * 70 + "A": 1, "x" * 70 + "B": 2, "y" * 70: 3, "z" * 63: 4, "z" * 63 + "+w": 5, "v" * 70: 6}
    found = []
    for name in ("y" * 63, "y" * 59 + ".001", "x" * 63, "z" * 63, "v" * 62):
        probe = bpy.data.objects.new(name, None)
        found.append(XU._expression_of(probe, names, arms["A"]))
        bpy.data.objects.remove(probe)
    probe = bpy.data.objects.new("x" * 63, None)
    probe[XU.EXPRESSION_PROP] = "x" * 70 + "B"
    found.append(XU._expression_of(probe, names, arms["A"]))
    bpy.data.objects.remove(probe)
    check("a 63-byte name matches the one expression it starts; two, an exact name among them, ask for "
          "mfb_expression; a shorter one must be exact; mfb_expression names it in full",
          found[0] == (3, "") and found[1] == (3, "") and found[2][0] is None and "mfb_expression" in found[2][1]
          and found[3][0] is None and found[4] == (None, "v" * 62) and found[5] == (2, ""), str(found))
    st.propagation, st.strength, st.keep_sculpt = "KEEP", 1.0, False
    base = next(iter(sets[two] & sets[three]))
    dna_0 = __import__("copy").deepcopy(XU._dna(arms["A"]))
    mi_k = int(head_of(arms["A"])["mfb_mesh_index"])
    edit = np.random.default_rng(1).normal(size=(len(dna_0.meshes[mi_k].positions), 3)).astype(np.float32)

    def keep(edited):
        """Propagate an edit of `edited` in KEEP on a copy of the DNA: (correctives in poses it fires in, the
        largest change left in any of their poses, correctives it changed that didn't change, channels added)"""
        dna_k = __import__("copy").deepcopy(dna_0)
        es = X.pose_set(graph, edited)
        hit = {c: X.pose_set(graph, c) for c, e in graph.items() if e.is_psd and c != edited
               and es < X.pose_set(graph, c)}
        old_k = {ch: X.target_delta(dna_k, mi_k, ch).copy() for c in hit for ch in X.channels_for(dna_k, c)}
        n_ch = len(dna_k.definition.blend_shape_channel_names)
        changed = X.propagate(dna_k, graph, edited, mi_k, edit, mode="KEEP")
        worst = 0.0
        for c, s in hit.items():        # in c's pose: the edit, and the change of every corrective firing there
            total = edit.astype(np.float64).copy()
            for d, sd in hit.items():
                if sd <= s:
                    for ch in X.channels_for(dna_k, d):
                        total += X.target_delta(dna_k, mi_k, ch) - old_k.get(ch, 0)
            worst = max(worst, np.abs(total).max())
        idle = [c for c in changed if not any(np.abs(X.target_delta(dna_k, mi_k, ch) - old_k.get(ch, 0)).max() > 0
                                              for ch in X.channels_for(dna_k, c))]
        return hit, worst, idle, len(dna_k.definition.blend_shape_channel_names) - n_ch, changed

    for edited in (base, two, by_name.get("jawOpenExtreme", jaw)):
        hit, worst, idle, added, changed = keep(edited)
        check(f"KEEP: an edit of {graph[edited].name} leaves the pose of each of the {len(hit)} correctives "
              f"firing with it as it was; only those it changes are reported and get channels",
              worst < 1e-4 and not idle and added <= len(changed),
              f"largest change {worst:.6f}, {len(changed)} changed, {len(idle)} unchanged among them, "
              f"{added} channels added")

    # --- Apply Sculpt on A, Apply From Mesh on B with the same shape
    select(arms["A"], "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    sculpt = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == arms["A"])
    co = np.zeros(len(sculpt.data.vertices) * 3, np.float32)
    sculpt.data.vertices.foreach_get("co", co)
    sculpt.data.vertices.foreach_set("co", nudged(co.reshape(-1, 3), 3).astype(np.float32).ravel())
    sculpt.data.update()
    scan = sculpt.copy()
    scan.data = sculpt.data.copy()
    for key in ("mfb_sculpt_for", "mfb_sculpt_rig"):
        del scan[key]
    scan.name = "scan_jawOpen"
    ctx.scene.collection.objects.link(scan)
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    check("Apply Sculpt on A", err is None, err or "")
    select(arms["B"], "jawOpen")
    st.source_mesh = scan
    tri = scan.modifiers.new("Triangulate", "TRIANGULATE")      # as it shows: other faces, the same vertex order
    err = run(bpy.ops.mfb.expr_apply_mesh)
    scan.modifiers.remove(tri)
    check("Apply From Mesh on B, with the mesh triangulated", err is None, err or "")
    a, b = shapes(arms["A"], watched), shapes(arms["B"], watched)
    check("B's DNA is A's: same deltas, same propagated channels",
          same(a, b) and any(np.abs(x).max() > 0 for x in a[jaw]), f"{sum(len(v) for v in b.values())} channels")
    check("the mesh is kept", scan.name in bpy.data.objects)

    # --- what B can't use: nothing changes
    before, n_channels = shapes(arms["B"], watched), channel_count(arms["B"])
    keys_before, commits = keys_of(head_of(arms["B"])), pose_ui.commits
    copy_b = Path(arms["B"]["mfb_head_dna"])
    bytes_b = copy_b.read_bytes()
    small = bpy.data.objects.new("small", bpy.data.meshes.new("small"))
    small.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    ctx.scene.collection.objects.link(small)
    st.source_mesh = small
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a mesh with another vertex count is refused", err is not None and "vertices" in err, err or "ran")
    mixed = bpy.data.objects.new("mixed", reordered(scan.data, swapped(scan.data)))
    ctx.scene.collection.objects.link(mixed)
    st.source_mesh = mixed
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a mesh with two vertices exchanged is refused, by name", err is not None and "another vertex order" in err
          and "The faces of mixed" in err, err or "ran")
    st.source_mesh = scan
    turn = reverse_modifier(scan)
    err = run(bpy.ops.mfb.expr_apply_mesh)
    scan.modifiers.remove(turn)
    check("one whose modifier reorders its vertices too", err is not None and "another vertex order" in err,
          err or "ran")
    st.source_mesh = head_of(arms["B"])
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("the head itself is refused", err is not None and "own head" in err, err or "ran")
    st.source_mesh = scan
    arms["B"][rig.PROP_LOD] = 1
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("with the Face Rig at LOD 1, it is refused", err is not None and "LOD" in err, err or "ran")
    arms["B"][rig.PROP_LOD] = 0
    arms["B"][rig.PROP_EDITING] = "head"
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("while the Pose Editor holds the head, it is refused", err is not None and "Pose Editor" in err,
          err or "ran")
    del arms["B"][rig.PROP_EDITING]
    graph_b = XU._graph(arms["B"])                  # B's list, with one name its DNA doesn't give that control
    st.expressions[st.expr_index].name = "renamed"
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("an expression list that isn't the head's is refused", err is not None and "click Refresh" in err,
          err or "ran")
    st.expressions[st.expr_index].name = graph_b[st.expressions[st.expr_index].control].name
    twin_head = head_of(arms["B"]).copy()
    twin_head.data = head_of(arms["B"]).data.copy()
    ctx.scene.collection.objects.link(twin_head)
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a duplicated head is refused", err is not None and "LOD 0 head meshes" in err, err or "ran")
    bpy.data.objects.remove(twin_head)
    if joint_posed is not None:
        select(arms["B"], graph[joint_posed].name)
        err = run(bpy.ops.mfb.expr_apply_mesh)
        check("a corrective a joint pose drives is refused", err is not None and "pose of the joints" in err,
              err or "ran")
        sculpts = len([o for o in bpy.data.objects if "mfb_sculpt_for" in o])
        err = run(bpy.ops.mfb.expr_sculpt)
        check("Sculpt Expression refuses it too, the head left shown",
              err is not None and "pose of the joints" in err and not head_of(arms["B"]).hide_get()
              and sculpts == len([o for o in bpy.data.objects if "mfb_sculpt_for" in o]), err or "ran")
    check("and B's DNA, shape keys and working copy are unchanged", same(before, shapes(arms["B"], watched), atol=0)
          and channel_count(arms["B"]) == n_channels and same_keys(keys_before, keys_of(head_of(arms["B"])))
          and pose_ui.commits == commits and Path(arms["B"]["mfb_head_dna"]) == copy_b
          and copy_b.read_bytes() == bytes_b)

    # --- Apply Collection, the meshes in opposite orders: C/D carry, E/F keep
    pose_of = {c: posed(arms["C"], graph[c].name) for c in (jaw, combo, two, three)}
    targets = {jaw: nudged(pose_of[jaw], 2), combo: nudged(pose_of[combo], 4), two: nudged(pose_of[two], 3),
               three: nudged(pose_of[three], 5)}
    locked_name = next(e.name for c, e in graph.items() if not e.is_psd and c != jaw and all(
        c not in sets.get(x, ()) for x in (combo, two, three)))
    locked = by_name[locked_name]
    rest = XU._world(head_of(arms["C"]), XU._basis_coords(head_of(arms["C"])))
    colls = {}
    for k, forward in (("C", False), ("D", True), ("E", False), ("F", True)):
        coll = colls[k] = bpy.data.collections.new(f"scans_{k}")
        ctx.scene.collection.children.link(coll)
        order = [jaw, two, combo, three] if forward else [three, combo, two, jaw]
        for c in order:
            obj = mesh_like(arms["C"], "SCULPT_jawOpen.001" if c == jaw else f"shape_{c}", targets[c], coll)
            if c != jaw:
                obj[XU.EXPRESSION_PROP] = graph[c].name     # names of correctives can be long
        mesh_like(arms["C"], locked_name, nudged(rest, 5), coll)
        mesh_like(arms["C"], "notAnExpression", rest, coll)
        if joint_posed is not None:
            mesh_like(arms["C"], "joint", rest, coll)[XU.EXPRESSION_PROP] = graph[joint_posed].name
    for k, mode in (("C", "CARRY"), ("D", "CARRY"), ("E", "KEEP"), ("F", "KEEP")):
        st.propagation = mode
        select(arms[k])
        st.expressions[[e.control for e in st.expressions].index(locked)].locked = True
        before_locked = shapes(arms[k], [locked])
        st.source_collection = colls[k]
        err = run(bpy.ops.mfb.expr_apply_collection)
        check(f"Apply Collection on {k} ({mode})", err is None, err or "")
        check(f"{k}: the locked, unnamed and joint-posed ones are skipped and reported",
              same(before_locked, shapes(arms[k], [locked]), atol=0) and locked_name in st.status
              and "notAnExpression" in st.status
              and (joint_posed is None or graph[joint_posed].name in st.status), st.status)
    for k1, k2, mode in (("C", "D", "CARRY"), ("E", "F", "KEEP")):
        check(f"{mode}: the result doesn't depend on the order the meshes are listed in",
              same(shapes(arms[k1], watched), shapes(arms[k2], watched)),
              f"largest difference {biggest(shapes(arms[k1], watched), shapes(arms[k2], watched)):.6f} cm")
        for c in (jaw, combo, two, three):
            err_mm = np.abs(posed(arms[k1], graph[c].name) - targets[c]).max() * 1000
            check(f"{mode}: {k1} shows the {graph[c].name} mesh in that expression", err_mm < 0.05,
                  f"max error {err_mm:.3f} mm")

    # --- batches refused before anything changes, or given back when one fails half way
    select(arms["C"])
    before, n_channels = shapes(arms["C"], watched), channel_count(arms["C"])
    keys_before, commits = keys_of(head_of(arms["C"])), pose_ui.commits
    bad = bpy.data.collections.new("bad")
    ctx.scene.collection.children.link(bad)
    mesh_like(arms["C"], "jawOpen", targets[jaw], bad)
    twin = mesh_like(arms["C"], "SCULPT_jawOpen", targets[jaw], bad)
    st.source_collection = bad
    err = run(bpy.ops.mfb.expr_apply_collection)
    check("two meshes for one expression are refused", err is not None and "Several meshes" in err, err or "ran")
    bpy.data.objects.remove(twin)
    small_c = bpy.data.objects.new("x", small.data)
    small_c[XU.EXPRESSION_PROP] = graph[combo].name
    bad.objects.link(small_c)
    err = run(bpy.ops.mfb.expr_apply_collection)
    check("a mesh with another vertex count is refused", err is not None and "Nothing applied" in err, err or "ran")
    bpy.data.objects.remove(small_c)
    good_y = mesh_like(arms["C"], "y", targets[combo], bad)
    good_y[XU.EXPRESSION_PROP] = graph[combo].name
    own_y = good_y.data
    good_y.data = reordered(own_y, swapped(own_y))
    err = run(bpy.ops.mfb.expr_apply_collection)
    good_y.data = own_y
    check("one mesh in another vertex order among good ones: nothing is applied", err is not None
          and "Nothing applied: The faces of y" in err and "jawOpen" not in err, err or "ran")
    head_c, evaluated, calls = head_of(arms["C"]), XU._evaluated_coords, []
    XU._set_raw(arms["C"], {next(a for a in rig.runtime(arms["C"], "head").raw_attrs if "_q" not in a): 0.4})
    jaw_attr = next(iter(XU._expression_values(arms["C"], graph, jaw)))
    del arms["C"].pose.bones[rig.FACE_ROOT][jaw_attr]       # one the batch sets, which the face didn't have
    pose_before = XU._pose_state(arms["C"])         # a pose of the user's, in Raw mode

    def cut(context, obj):
        """The head loses its vertices the second time it is posed for a shape: a failure half way."""
        co = evaluated(context, obj)
        if obj == head_c:
            calls.append(1)
            return co[:1] if len(calls) >= 2 else co
        return co
    turn = reverse_modifier(head_c)
    err = run(bpy.ops.mfb.expr_apply_collection)
    head_c.modifiers.remove(turn)
    check("a modifier on the head that reorders its vertices: nothing is applied, the pose given back",
          err is not None and "changes its vertex order" in err and "Nothing applied" in err
          and XU._pose_state(arms["C"]) == pose_before, err or "ran")
    XU._evaluated_coords = cut
    try:
        err = run(bpy.ops.mfb.expr_apply_collection)
    finally:
        XU._evaluated_coords = evaluated
    check("a failure half way is reported", err is not None and "Nothing applied" in err and len(calls) == 2,
          err or "ran")
    check("and C's DNA, shape keys and working copy are as before", same(before, shapes(arms["C"], watched), atol=0)
          and channel_count(arms["C"]) == n_channels and same_keys(keys_before, keys_of(head_c))
          and pose_ui.commits == commits)
    check("and its face is back in the user's raw pose, without an attribute it didn't have",
          XU._pose_state(arms["C"]) == pose_before and pose_before[1][jaw_attr] is None,
          str([(k, v, XU._pose_state(arms["C"])[1].get(k)) for k, v in pose_before[1].items()
               if XU._pose_state(arms["C"])[1].get(k) != v][:5]))
    arms["C"][rig.PROP_DRIVE] = "BOARD"             # the face board drives it: Raw values follow the board
    path_c = Path(arms["C"]["mfb_head_dna"])
    bytes_c = path_c.read_bytes()
    theirs = path_c.with_name(path_c.name + ".part")       # another program's file, next to the working copy
    with open(theirs, "xb") as f:                           # in this run's own folder
        f.write(b"theirs")
    written = pose_ui.write_dna

    def broken(dna, path, *a, **k):
        Path(path).write_bytes(b"cut")
        raise OSError("disk full")
    pose_ui.write_dna = broken
    try:
        err = run(bpy.ops.mfb.expr_apply_collection)
    finally:
        pose_ui.write_dna = written
    check("a working copy that can't be written gives everything back", err is not None and "disk full" in err
          and same(before, shapes(arms["C"], watched), atol=0) and channel_count(arms["C"]) == n_channels
          and same_keys(keys_before, keys_of(head_c)) and arms["C"][rig.PROP_DRIVE] == "BOARD"
          and Path(arms["C"]["mfb_head_dna"]).read_bytes() == bytes_c
          and list(path_c.parent.glob("*.part")) == [theirs] and theirs.read_bytes() == b"theirs", err or "ran")

    # --- a failure once the working copy is written keeps the edit everywhere
    refresh = pose_ui.refresh_lists

    def failing(context):
        raise ValueError("refresh failed")
    pose_ui.refresh_lists = failing
    saved_commits = pose_ui.commits
    try:
        err = run(bpy.ops.mfb.expr_apply_collection)
    finally:
        pose_ui.refresh_lists = refresh
    from mfb.dna.writer import dna_bytes
    check("an error after the working copy is written keeps the edit: file, DNA and keys agree",
          err is not None and "saved to the working copy" in err and pose_ui.commits == saved_commits + 1
          and Path(arms["C"]["mfb_head_dna"]).read_bytes() == dna_bytes(XU._dna(arms["C"]))
          and not same(before, shapes(arms["C"], watched)) and not same_keys(keys_before, keys_of(head_c))
          and list(path_c.parent.glob("*.part")) == [theirs] and theirs.read_bytes() == b"theirs", err or "ran")
    theirs.unlink()
    first = pose_ui._new_working_copy(arms["C"], "head")
    second = pose_ui._new_working_copy(arms["C"], "head")
    check("a new working copy's name is taken as it is chosen: two at once get two files",
          first != second and first.exists() and second.exists(), f"{first.name} {second.name}")
    first.unlink(); second.unlink()

    real_copy = XU.copy

    def no_memory(*a, **k):
        raise MemoryError("no memory")
    XU.copy = __import__("types").SimpleNamespace(deepcopy=no_memory)
    before, keys_before = shapes(arms["C"], watched), keys_of(head_c)
    XU._set_raw(arms["C"], {jaw_attr: 0.3})
    pose_before = XU._pose_state(arms["C"])
    try:
        err = run(bpy.ops.mfb.expr_apply_collection)
    finally:
        XU.copy = real_copy
    check("a failure before the batch's backup is made gives the face back its pose, nothing applied",
          err is not None and "no memory" in err and XU._pose_state(arms["C"]) == pose_before
          and same(before, shapes(arms["C"], watched), atol=0) and same_keys(keys_before, keys_of(head_c)),
          err or "ran")

    # --- D moved, turned and scaled: an exact copy of the posed head adds nothing
    d = arms["D"]
    st.propagation = "KEEP"
    d.location, d.rotation_euler, d.scale = (0.3, -0.2, 0.1), (0.1, 0.2, 0.5), (1.5, 1.5, 1.5)
    ctx.view_layer.update()
    before = shapes(d, [jaw])
    exact = mesh_like(d, "exact", posed(d, "jawOpen"))
    st.source_mesh = exact
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("on a moved rig, an exact copy of the posed head adds nothing",
          err is None and biggest(before, shapes(d, [jaw])) < 1e-3,
          err or f"{biggest(before, shapes(d, [jaw])):.6f} cm")
    own_exact = exact.data
    exact.data = points_only(own_exact)
    done, warned = Op(XU.MFB_OT_expr_apply_mesh).run()
    exact.data = own_exact
    check("its points alone are taken too, with a warning that their order couldn't be checked",
          done == {"FINISHED"} and biggest(before, shapes(d, [jaw])) < 1e-3
          and any("exact has no edges" in w for w in warned), str(warned))
    child = mesh_like(d, "exact_child", posed(d, "jawOpen"))
    child.parent = d
    child.matrix_parent_inverse = d.matrix_world.inverted()
    st.source_mesh = child
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a copy parented to the armature is accepted, and adds nothing",
          err is None and biggest(before, shapes(d, [jaw])) < 1e-3,
          err or f"{biggest(before, shapes(d, [jaw])):.6f} cm")
    select(d, "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    check("Sculpt Expression then Apply Sculpt with no edit add nothing",
          err is None and biggest(before, shapes(d, [jaw])) < 1e-3,
          err or f"{biggest(before, shapes(d, [jaw])):.6f} cm")

    # --- Neutral From Mesh on B: the Basis becomes the mesh, every key keeps its offset, lower LODs too
    select(arms["B"], "jawOpen")
    bpy.ops.mfb.expr_neutral()
    head = head_of(arms["B"])
    basis = XU._basis_coords(head)
    key = head.data.shape_keys.key_blocks[1]
    offset = keys_of(head)[key.name].reshape(-1, 3) - basis
    lod1 = next(o for o in arms["B"].children if o.type == "MESH" and o.data.name.startswith("head_lod1_mesh"))
    if lod1.data.shape_keys is None:
        lod1.shape_key_add(name="Basis", from_mix=False)
    extra = lod1.shape_key_add(name="test_offset", from_mix=False)
    lco = keys_of(lod1)["test_offset"].reshape(-1, 3)
    lco[:, 2] += 0.004
    extra.data.foreach_set("co", lco.ravel())
    lod1_offset = lco - XU._basis_coords(lod1)
    neutral = mesh_like(arms["B"], "scan_neutral", nudged(XU._world(head, basis), 1))
    st.source_mesh = neutral
    st.mode = "NEUTRAL"
    keys_b, keys_lod1 = keys_of(head), keys_of(lod1)
    dup = lod1.copy()
    dup.data = lod1.data.copy()
    ctx.scene.collection.objects.link(dup)
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("a lower LOD with two meshes is refused, the head given back", err is not None and "meshes for" in err
          and same_keys(keys_b, keys_of(head)) and same_keys(keys_lod1, keys_of(lod1)), err or "ran")
    bpy.data.objects.remove(dup)
    own_neutral, own_lod1, dna_b, commits = neutral.data, lod1.data, XU._dna(arms["B"]), pose_ui.commits
    positions_b = [m.positions.copy() for m in dna_b.meshes]

    def b_unchanged():
        return (same_keys(keys_b, keys_of(head)) and XU._dna(arms["B"]) is dna_b and pose_ui.commits == commits
                and all(np.array_equal(m.positions, p) for m, p in zip(dna_b.meshes, positions_b)))
    neutral.data = reordered(own_neutral, swapped(own_neutral))
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    neutral.data = own_neutral
    check("Neutral From Mesh: a mesh with two vertices exchanged is refused, nothing changed", err is not None
          and "The faces of scan_neutral suggest another vertex order" in err and b_unchanged(), err or "ran")
    wrong = lod1.data = reordered(own_lod1, swapped(own_lod1))
    wrong_co = coords(wrong)
    G.start(arms["B"], dna_b, 2)
    built = [o for o in arms["B"].children if G.PROP_BUILT in o]
    for label, op in (("Neutral From Mesh", bpy.ops.mfb.expr_neutral_from_mesh),
                      ("Apply Neutral", bpy.ops.mfb.expr_apply_neutral)):
        err = run(op)
        check(f"{label}: a lower LOD in another vertex order is refused, nothing changed, the game LOD preview still on",
              err is not None and "another vertex order" in err and "turn off Update Lower LODs" in err
              and b_unchanged() and lod1.data == wrong and np.array_equal(coords(wrong), wrong_co)
              and G.previewing(arms["B"]) and built
              and built == [o for o in arms["B"].children if G.PROP_BUILT in o], err or "ran")
    lod1.data = own_lod1
    lod2 = next(o for o in built if o.data.name.startswith("head_lod2_mesh"))
    twin = lod2.copy()                              # the user's, as Shift+D makes it: it stays when the preview ends
    twin.data = reordered(lod2.data, swapped(lod2.data))
    ctx.scene.collection.objects.link(twin)
    for label, op in (("Neutral From Mesh", bpy.ops.mfb.expr_neutral_from_mesh),
                      ("Apply Neutral", bpy.ops.mfb.expr_apply_neutral)):
        err = run(op)
        check(f"{label}: so is a copy of a preview mesh, in another vertex order", err is not None
              and f"The faces of {twin.name} suggest another vertex order" in err and b_unchanged()
              and G.previewing(arms["B"]) and twin.get(G.PROP_BUILT) == lod2.get(G.PROP_BUILT), err or "ran")
    bpy.data.objects.remove(twin)
    G.stop(arms["B"])
    real_copy = XU.copy
    XU.copy = __import__("types").SimpleNamespace(deepcopy=lambda *a, **k: (_ for _ in ()).throw(MemoryError("nm")))
    try:
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    finally:
        XU.copy = real_copy
    check("a failure before the neutral's backup is made gives the head back", err is not None and "nm" in err
          and same_keys(keys_b, keys_of(head)), err or "ran")
    to_dna = XU._to_dna

    def no_memory_dna(*a, **k):
        raise MemoryError("nm2")
    XU._to_dna = no_memory_dna
    try:
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    finally:
        XU._to_dna = to_dna
    check("a failure as the neutral is measured gives the head back", err is not None and "nm2" in err
          and same_keys(keys_b, keys_of(head)), err or "ran")
    own_lod1 = lod1.data
    lod1.data = small.data.copy()
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    lod1.data = own_lod1
    check("a lower LOD whose topology changed is refused, the head given back",
          err is not None and "topology was changed" in err and same_keys(keys_b, keys_of(head)), err or "ran")
    twin_head = head.copy()
    twin_head.data = head.data.copy()
    ctx.scene.collection.objects.link(twin_head)
    positions_b = XU._dna(arms["B"]).meshes[int(head["mfb_mesh_index"])].positions.copy()
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("Apply Neutral with a duplicated head is refused, the DNA unchanged",
          err is not None and "LOD 0 head meshes" in err
          and np.array_equal(XU._dna(arms["B"]).meshes[int(head["mfb_mesh_index"])].positions, positions_b),
          err or "ran")
    bpy.data.objects.remove(twin_head)
    body = lod1.copy()                              # a body mesh of a combined rig whose index is LOD 1's
    body.data = lod1.data.copy()
    body["mfb_role"] = "body"
    ctx.scene.collection.objects.link(body)
    body_keys = keys_of(body)
    bones_b = np.array([b.head_local for b in arms["B"].data.bones])
    dna_b = XU._dna(arms["B"])
    written = pose_ui.write_dna

    def full(dna, path, *a, **k):
        raise OSError("disk full")
    pose_ui.write_dna = full
    try:
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    finally:
        pose_ui.write_dna = written
    check("Neutral From Mesh that can't write gives back the head, lower LODs, bones and DNA",
          err is not None and "disk full" in err and same_keys(keys_b, keys_of(head))
          and same_keys(keys_lod1, keys_of(lod1)) and XU._dna(arms["B"]) is dna_b
          and np.abs(np.array([b.head_local for b in arms["B"].data.bones]) - bones_b).max() < 1e-6, err or "ran")
    neutral.modifiers.new("Triangulate", "TRIANGULATE")
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("Neutral From Mesh on B, again, with the mesh triangulated", err is None, err or "")
    check("a body mesh with a head LOD's index is left alone", same_keys(body_keys, keys_of(body)))
    bpy.data.objects.remove(body)
    moved_b = np.abs(np.array([b.head_local for b in arms["B"].data.bones]) - bones_b).max()
    check("its joints moved once (the face moved up to 1 mm)", 0.5e-3 < moved_b < 1.5e-3,
          f"bones moved up to {moved_b * 1000:.3f} mm")
    new_basis = XU._basis_coords(head)
    dna = XU._dna(arms["B"])
    space = XU._space(arms["B"], dna)
    check("the head's Basis is the mesh",
          np.abs(XU._world(head, new_basis) - XU._world(neutral, XU._basis_coords(neutral))).max() < 1e-6)
    check("another shape key keeps its offset from the Basis",
          np.abs(keys_of(head)[key.name].reshape(-1, 3) - new_basis - offset).max() < 1e-6, key.name)
    lod1_basis = XU._basis_coords(lod1)
    lod1_dna = XU._to_blender(space, dna.meshes[int(lod1["mfb_mesh_index"])].positions)
    check("a lower LOD moved, and its other key kept its offset",
          np.abs(lod1_basis - lod1_dna).max() < 1e-6
          and np.abs(keys_of(lod1)["test_offset"].reshape(-1, 3) - lod1_basis - lod1_offset).max() < 1e-6)
    check("the DNA's neutral is the mesh",
          np.abs(dna.meshes[int(head["mfb_mesh_index"])].positions - XU._to_dna(space, new_basis)).max() < 1e-4,
          st.status)

    neutral.modifiers.clear()
    neutral.data = points_only(neutral.data)
    neutral.data.vertices[0].co.y -= 0.001
    neutral.data.update()
    lod1.data = points_only(own_lod1)
    done, warned = Op(XU.MFB_OT_expr_neutral_from_mesh).run()

    def unchecked(warned):
        return sorted(w.split(" has no edges")[0] for w in warned if "has no edges: its vertex order" in w)
    check("Neutral From Mesh takes points alone, with a warning that their order couldn't be checked; a lower LOD too",
          done == {"FINISHED"} and unchecked(warned) == sorted(["scan_neutral", lod1.name])
          and np.abs(XU._world(head, XU._basis_coords(head))
                     - XU._world(neutral, XU._basis_coords(neutral))).max() < 1e-6, str(warned))
    G.start(arms["B"], XU._dna(arms["B"]), 2)
    lod2 = next(o for o in arms["B"].children if G.PROP_BUILT in o and o.data.name.startswith("head_lod2_mesh"))
    twin = lod2.copy()
    twin.data = lod2.data.copy()
    ctx.scene.collection.objects.link(twin)
    twin_co = coords(twin.data)
    XU._set_basis(head, XU._local(head, nudged(XU._world(head, XU._basis_coords(head)), 1)))
    err = run(bpy.ops.mfb.expr_apply_neutral)
    dna = XU._dna(arms["B"])
    off = np.abs(XU._basis_coords(twin) - XU._to_blender(
        XU._space(arms["B"], dna), dna.meshes[int(twin["mfb_mesh_index"])].positions)).max()
    check("Apply Neutral ends the game LOD preview, and a copy of a preview mesh moves with the neutral, like a lower "
          "LOD", err is None and not G.previewing(arms["B"]) and G.PROP_BUILT not in twin and off < 1e-6
          and np.abs(coords(twin.data) - twin_co).max() > 5e-4, err or f"{off:.2e}")
    bpy.data.objects.remove(twin)
    head.data = points_only(head.data)
    head.data.vertices[0].co.y += 0.001
    head.data.update()
    done, warned = Op(XU.MFB_OT_expr_apply_neutral).run()
    check("Apply Neutral: the same warning for the head and a lower LOD left without edges, once each",
          done == {"FINISHED"} and unchecked(warned) == sorted([head.name, lod1.name]), str(warned))

    # --- A moved: a sculpt made before sculpts stood over the head (head coordinates, at the origin) adds nothing
    st.mode = "EXPRESSION"
    a_arm = arms["A"]
    a_arm.location = (0.2, 0.1, -0.3)
    ctx.view_layer.update()
    before = shapes(a_arm, [jaw])
    select(a_arm, "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    head_of(a_arm).hide_set(False)
    old = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == a_arm)
    del old[XU.SCULPT_WORLD]
    old.matrix_world = __import__("mathutils").Matrix.Identity(4)
    olds = bpy.data.collections.new("old_sculpts")
    ctx.scene.collection.children.link(olds)
    olds.objects.link(old)
    st.source_collection = olds
    err = run(bpy.ops.mfb.expr_apply_collection)
    check("Apply Collection: a sculpt made by an earlier version, on a moved rig, adds nothing",
          err is None and biggest(before, shapes(a_arm, [jaw])) < 1e-3,
          err or f"{biggest(before, shapes(a_arm, [jaw])):.6f} cm")
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    check("Apply Sculpt: the same sculpt adds nothing", err is None and biggest(before, shapes(a_arm, [jaw])) < 1e-3,
          err or f"{biggest(before, shapes(a_arm, [jaw])):.6f} cm")
    select(a_arm, "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    old = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == a_arm)
    del old[XU.SCULPT_WORLD]
    old.matrix_world = __import__("mathutils").Matrix.Translation((0.002, 0.0, 0.0))     # moved as an object
    co = np.zeros(len(old.data.vertices) * 3, np.float32)
    old.data.vertices.foreach_get("co", co)
    expected = XU._world(head_of(a_arm), co.reshape(-1, 3) + (0.002, 0.0, 0.0))
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    off = np.abs(posed(a_arm, "jawOpen") - expected).max() * 1000
    check("a sculpt made by an earlier version and moved as an object shows as it was read before",
          err is None and off < 0.05, err or f"max error {off:.3f} mm")
    select(a_arm, "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    head_of(a_arm).hide_set(False)
    old = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == a_arm)
    del old[XU.SCULPT_WORLD]
    co = np.zeros(len(old.data.vertices) * 3, np.float32)
    old.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mine = XU._sculpt_world(old, head_of(a_arm), co, a_arm)
    theirs_d = XU._sculpt_world(old, head_of(arms["D"]), co, arms["D"])
    check("an earlier version's sculpt is read in its own head's space, another character's as it shows",
          np.allclose(mine, XU._world(head_of(a_arm), XU._world(old, co)))
          and np.allclose(theirs_d, XU._world(old, co)))
    bpy.data.objects.remove(old)

    # --- controls numbered anew: sculpts and locks follow the expression's name
    select(a_arm, "jawOpen")
    bpy.ops.mfb.expr_sculpt()
    head_of(a_arm).hide_set(False)
    new_sculpt = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == a_arm)
    other = next(c for c in graph if c != jaw)
    new_sculpt["mfb_sculpt_for"] = other            # the number the DNA now gives another expression
    legacy = new_sculpt.copy()
    del legacy[XU.EXPRESSION_PROP]
    legacy.name = "SCULPT_jawOpen"
    check("a sculpt follows its expression's name when the DNA numbers controls anew; an earlier version's by its "
          "object name", XU._sculpt_control(new_sculpt, graph) == jaw and XU._sculpt_control(legacy, graph) == jaw,
          f"{XU._sculpt_control(new_sculpt, graph)} {XU._sculpt_control(legacy, graph)}")
    long = next(e.name for c, e in graph.items() if len(("SCULPT_" + e.name).encode()) > 70
                and sum(n.startswith(e.name[:56]) for n in by_name) == 1)
    legacy["mfb_sculpt_for"] = other
    legacy.name = ("SCULPT_" + long)[:63]           # cut by Blender 4, the number another expression's now
    cut_ok = XU._sculpt_control(legacy, graph) == by_name[long]
    legacy.name = "SCULPT_" + "x" * 56              # cut, and starting no expression: its number
    none_ok = XU._sculpt_control(legacy, graph) == other
    shared = next(p for p in (n[:56] for n in by_name if len(n) > 56) if sum(n.startswith(p) for n in by_name) > 1)
    legacy.name = "SCULPT_" + shared                # cut, starting several: its number may be any of them now
    legacy["mfb_sculpt_for"] = by_name[next(n for n in by_name if n.startswith(shared))]
    check("a cut sculpt name finds its one expression before an outdated number; one that may be several is refused",
          cut_ok and none_ok and XU._sculpt_control(legacy, graph) is None, long)
    bpy.data.objects.remove(new_sculpt)
    bpy.data.objects.remove(legacy)
    item = st.expressions[[e.name for e in st.expressions].index(graph[two].name)]
    item.locked, item.control = True, other         # as if the list came from a DNA numbering it otherwise
    bpy.ops.mfb.expr_refresh()
    check("Refresh keeps a lock on its expression's name",
          [e.locked for e in st.expressions if e.name == graph[two].name] == [True]
          and not any(e.locked for e in st.expressions if e.control == other))
    st.expressions[[e.name for e in st.expressions].index(graph[two].name)].locked = False

    # --- A's base edited with Apply From Mesh in KEEP: its unedited two- and three-way poses don't move
    poses_k = {c: posed(a_arm, graph[c].name) for c in (two, three)}
    select(a_arm, graph[base].name)
    st.source_mesh = mesh_like(a_arm, "base_scan", nudged(posed(a_arm, graph[base].name), 2))
    err = run(bpy.ops.mfb.expr_apply_mesh)
    moved = max(np.abs(posed(a_arm, graph[c].name) - poses_k[c]).max() for c in (two, three)) * 1000
    check(f"KEEP on {graph[base].name}: {graph[two].name} and {graph[three].name} keep their pose",
          err is None and moved < 0.01, err or f"moved {moved:.4f} mm")
    pose_three = posed(a_arm, graph[three].name)
    select(a_arm, graph[two].name)
    st.source_mesh = mesh_like(a_arm, "two_scan", nudged(posed(a_arm, graph[two].name), 2))
    err = run(bpy.ops.mfb.expr_apply_mesh)
    moved = np.abs(posed(a_arm, graph[three].name) - pose_three).max() * 1000
    check(f"KEEP on {graph[two].name}: {graph[three].name} keeps its pose", err is None and moved < 0.01,
          err or f"moved {moved:.4f} mm")

    # --- A without the shape key of a DNA blend shape (assembled without Blend Shapes): refused
    head_a = head_of(a_arm)
    jaw_key = next(k for k, ch in head_a["mfb_shape_channels"].items() if ch in X.channels_for(XU._dna(a_arm), jaw))
    saved = dict(head_a["mfb_shape_channels"])
    head_a.shape_key_remove(head_a.data.shape_keys.key_blocks[jaw_key])     # its record stays
    select(a_arm, "jawOpen")
    st.source_mesh = scan
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a head lacking a DNA blend shape's key is refused", err is not None and "Blend Shapes on" in err,
          err or "ran")
    head_a["mfb_shape_channels"] = saved

    # --- A whose head topology was changed, then whose head is gone: refused, nothing written
    select(arms["A"], "jawOpen")
    head_a = head_of(arms["A"])
    before = shapes(arms["A"], [jaw])
    own = head_a.data
    other = small.data.copy()
    other.name = "head_lod0_mesh.999"
    head_a.data = other
    st.source_mesh = small
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("a head whose topology changed is refused", err is not None and "topology was changed" in err, err or "ran")
    st.mode = "NEUTRAL"
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("Neutral From Mesh too, before writing anything", err is not None and "topology was changed" in err
          and len(other.vertices) == 3, err or "ran")
    head_a.data = own
    head_a.parent = None
    st.mode = "EXPRESSION"
    st.source_mesh = scan
    err = run(bpy.ops.mfb.expr_apply_mesh)
    check("with no head, it is refused", err is not None and "no assembled LOD 0 head" in err, err or "ran")
    head_a.parent = arms["A"]
    check("and A's DNA is unchanged", same(before, shapes(arms["A"], [jaw]), atol=0))

    # --- vertex order on E: the sculpt mesh, a modifier on the head, then the head itself
    e_arm, head = arms["E"], head_of(arms["E"])
    select(e_arm, "jawOpen")
    objects = set(bpy.data.objects)
    for label, drive, add in (("order", "RAW", reverse_modifier),
                              ("count", "BOARD", lambda o: o.modifiers.new("Subsurf", "SUBSURF"))):
        XU._set_raw(e_arm, {jaw_attr: 0.35})
        e_arm[rig.PROP_DRIVE] = drive
        rig.update_rig(e_arm, force=True)           # on the board, the raw values follow it
        ctx.view_layer.update()
        pose_before = XU._pose_state(e_arm)
        mod = add(head)
        err = run(bpy.ops.mfb.expr_sculpt)
        head.modifiers.remove(mod)
        check(f"Sculpt Expression: a modifier on the head that changes its vertex {label} is refused; no sculpt mesh, "
              f"the head shown, its pose and drive mode ({drive}) given back", err is not None
              and f"changes its vertex {label}" in err and set(bpy.data.objects) == objects and not head.hide_get()
              and XU._pose_state(e_arm) == pose_before
              and (drive == "BOARD" or abs(pose_before[1][jaw_attr] - 0.35) < 1e-6), err or "ran")
    before, n_channels = shapes(e_arm, watched), channel_count(e_arm)
    keys_before, commits = keys_of(head), pose_ui.commits
    copy_e = Path(e_arm["mfb_head_dna"])
    bytes_e = copy_e.read_bytes()

    e_mesh = XU._dna(e_arm).meshes[int(head["mfb_mesh_index"])]
    layout_e = e_mesh.faces, e_mesh.layout_positions, len(e_mesh.positions)

    def e_unchanged():
        return (same(before, shapes(e_arm, watched), atol=0) and channel_count(e_arm) == n_channels
                and same_keys(keys_before, keys_of(head)) and pose_ui.commits == commits
                and Path(e_arm["mfb_head_dna"]) == copy_e and copy_e.read_bytes() == bytes_e)
    bpy.ops.mfb.expr_sculpt()
    head.hide_set(False)
    sculpt = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_rig") == e_arm)
    own_sculpt = sculpt.data
    sculpt.data = reordered(own_sculpt, swapped(own_sculpt))
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    check("Apply Sculpt: a sculpt mesh with two vertices exchanged is refused, kept, nothing changed",
          err is not None and f"The faces of {sculpt.name} suggest another vertex order" in err
          and sculpt.name in bpy.data.objects and e_unchanged(), err or "ran")
    sculpt.data = own_sculpt
    turn = reverse_modifier(head)
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    st.source_mesh = scan
    err2 = run(bpy.ops.mfb.expr_apply_mesh)
    head.modifiers.remove(turn)
    check("a modifier on the head that reorders its vertices: Apply Sculpt and Apply From Mesh refuse, nothing changed",
          all(e is not None and "changes its vertex order" in e for e in (err, err2)) and e_unchanged(),
          f"{err} / {err2}")

    XU._set_raw(e_arm, {})                          # the face at rest while Apply Sculpt is clicked
    turn = only_when(reverse_modifier(head), jaw_attr, ">")
    now = len(T.out_of_place(XU._evaluated_topology(ctx, head)[1], *layout_e))
    err = run(bpy.ops.mfb.expr_apply_sculpt)
    head.driver_remove('modifiers["Reverse"].show_viewport')
    head.modifiers.remove(turn)
    check("Apply Sculpt: a modifier that reorders the head only in the sculpt's expression is refused, nothing changed",
          now == 0 and err is not None and "changes its vertex order in jawOpen" in err and e_unchanged(),
          f"{now} {err or 'ran'}")
    st.keep_sculpt = True
    for label, add, sign, names in (
            ("one that reorders it only outside that expression is accepted", reverse_modifier, "<", []),
            ("one that leaves it points only there is accepted with a warning", points_modifier, ">", [head.name])):
        turn = only_when(add(head), jaw_attr, sign)
        mod_name = turn.name
        XU._set_raw(e_arm, {})
        now = len(T.out_of_place(XU._evaluated_topology(ctx, head)[1], *layout_e))
        done, warned = Op(XU.MFB_OT_expr_apply_sculpt).run()
        head.driver_remove(f'modifiers["{mod_name}"].show_viewport')
        head.modifiers.remove(turn)
        check(f"Apply Sculpt: {label}", done == {"FINISHED"} and unchecked(warned) == names
              and (now > 0) == (sign == "<"), f"{now} {warned}")
    sculpt.data = points_only(own_sculpt)
    points_modifier(head)
    said = {}
    one = bpy.data.collections.new("one")
    ctx.scene.collection.children.link(one)
    mesh_like(arms["C"], "jawOpen", targets[jaw], one)
    st.source_mesh, st.source_collection = scan, one
    for label, cls in (("Apply Sculpt", XU.MFB_OT_expr_apply_sculpt), ("Apply From Mesh", XU.MFB_OT_expr_apply_mesh),
                       ("Apply Collection", XU.MFB_OT_expr_apply_collection),
                       ("Sculpt Expression", XU.MFB_OT_expr_sculpt)):
        done, warned = Op(cls).run()
        said[label] = (done == {"FINISHED"}, unchecked(warned))
    head.modifiers.remove(head.modifiers["Points"])
    head.hide_set(False)
    check("a head that shows points only: each tool warns once that its order couldn't be checked, and Apply Sculpt "
          "for a sculpt mesh without edges too", said == {
              "Apply Sculpt": (True, sorted([sculpt.name, head.name])), "Apply From Mesh": (True, [head.name]),
              "Apply Collection": (True, [head.name]), "Sculpt Expression": (True, [head.name])}, str(said))
    for o in G.sculpts(e_arm, ctx.scene.objects):
        if o != sculpt:
            bpy.data.objects.remove(o)
    sculpt.data = own_sculpt
    st.keep_sculpt = False
    before, n_channels, commits = shapes(e_arm, watched), channel_count(e_arm), pose_ui.commits
    copy_e = Path(e_arm["mfb_head_dna"])
    bytes_e = copy_e.read_bytes()

    bpy.ops.object.select_all(action="DESELECT")
    ctx.view_layer.objects.active = head
    head.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.sort_elements(type="REVERSE", elements={"VERT"})
    bpy.ops.object.mode_set(mode="OBJECT")
    keys_before = keys_of(head)                     # in the new order: the tools must leave them so
    ctx.view_layer.objects.active = e_arm
    neutral_e = mesh_like(arms["C"], "neutral_e", nudged(rest, 1))
    objects = set(bpy.data.objects)
    said = {}
    for label, op, mode in (("Sculpt Expression", bpy.ops.mfb.expr_sculpt, "EXPRESSION"),
                            ("Apply Sculpt", bpy.ops.mfb.expr_apply_sculpt, "EXPRESSION"),
                            ("Apply From Mesh", bpy.ops.mfb.expr_apply_mesh, "EXPRESSION"),
                            ("Apply Collection", bpy.ops.mfb.expr_apply_collection, "EXPRESSION"),
                            ("Neutral From Mesh", bpy.ops.mfb.expr_neutral_from_mesh, "NEUTRAL"),
                            ("Apply Neutral", bpy.ops.mfb.expr_apply_neutral, "NEUTRAL")):
        st.mode = mode
        st.source_mesh = neutral_e if mode == "NEUTRAL" else scan
        said[label] = run(op)
    check("the head after Mesh > Sort Elements: every tool refuses it and says to assemble it again",
          all(e is not None and f"The faces of {head.name} suggest another vertex order than its DNA mesh" in e
              for e in said.values()), str({k: e and e[:60] for k, e in said.items()}))
    check("and nothing changed: the DNA, the shape keys, the working copy, the objects", e_unchanged()
          and set(bpy.data.objects) == objects)

    # --- G, a head without a face board: its rig doesn't run in Face Board mode, so a refusal has to write back the
    # pose it showed, set by hand
    g_arm = assemble(AssembleOptions(head_dna=head_path, name="G", materials=False, lods={0},
                                     face_board=False))["armatures"]["head"]
    head = head_of(g_arm)
    st.mode = "EXPRESSION"
    select(g_arm, "jawOpen")
    driven = sorted(rig.driven_bones(rig.runtime(g_arm, "head")))
    g_arm.pose.bones[driven[3]].rotation_euler = (0.1, 0.02, 0.0)
    head.data.shape_keys.key_blocks[5].value = 0.6
    ctx.view_layer.update()
    for label, op in (("Sculpt Expression", bpy.ops.mfb.expr_sculpt), ("Apply From Mesh", bpy.ops.mfb.expr_apply_mesh),
                      ("Apply Collection", bpy.ops.mfb.expr_apply_collection)):
        st.source_mesh = scan
        turn = reverse_modifier(head)
        was = shown(g_arm), g_arm.get(rig.PROP_DRIVE)
        err = run(op)
        head.modifiers.remove(turn)
        check(f"{label} refused on a head without a face board: its bones, shape weights and wrinkles are given back",
              err is not None and "changes its vertex order" in err and was[1] != "RAW"
              and (shown(g_arm), g_arm.get(rig.PROP_DRIVE)) == was
              and abs(was[0][1][head.name][5] - 0.6) < 1e-6, err or "ran")

    # --- H, with a body on one skeleton: posing the face runs the body rig, which writes over a bone adjusted by hand
    if body_path:
        h_arm = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path[0], name="H", materials=False,
                                         lods={0}))["armatures"]["head"]
        head = head_of(h_arm)
        select(h_arm, "jawOpen")
        only_body = rig.driven_bones(rig.runtime(h_arm, "body")) - rig.driven_bones(rig.runtime(h_arm, "head"))
        bone = h_arm.pose.bones[min(only_body)]
        bone.location, bone.rotation_euler = (0.01, 0.0, 0.02), (0.1, 0.0, 0.2)
        ctx.view_layer.update()
        for label, op in (("Sculpt Expression", bpy.ops.mfb.expr_sculpt),
                          ("Apply From Mesh", bpy.ops.mfb.expr_apply_mesh)):
            turn = reverse_modifier(head)
            was = shown(h_arm)
            err = run(op)
            head.modifiers.remove(turn)
            check(f"{label} refused on a character with a body: a body bone adjusted by hand stays so ({bone.name})",
                  err is not None and "changes its vertex order" in err and shown(h_arm) == was
                  and abs(bone.location.x - 0.01) < 1e-6, err or "ran")
    else:
        print("[INFO] no body DNA given: the character with a body isn't checked")
except Exception as exc:
    traceback.print_exc()
    check("the suite ran to the end", False, f"{type(exc).__name__}: {exc}")
finally:
    __import__("shutil").rmtree(out, ignore_errors=True)

print(f"\n{sum(results)}/{len(results)} checks passed")

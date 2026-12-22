"""Headless test of Edit Layers (#88) in the Expression Editor.

blender -b --factory-startup --python tests/blender_edit_layers_test.py -- <template.dna> <out_dir>

Two sculpts make two layers. Switching one off, fading it, reverting a change, merging and removing are each checked
against the blend shapes the working copy holds, the head's shape keys and the file written. So are what must change
nothing (a baked character, a head whose vertices moved, a failure before the file is written) and a failure after it.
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
from mfb.blender import edit_layers as L, expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.blender.meshio import key_positions, positions  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import dna_bytes  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "edit_layers_test.blend"))
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, name="L", materials=False))
arm = res["armatures"]["head"]
st = bpy.context.scene.mfb_expr
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def dna():
    return pose_ui.working_dna(arm, "head")


def control(name):
    return next(c for c, e in X.expression_graph(dna()).items() if e.name == name)


def shape(name, d=None):
    d = d or dna()
    chs = X.channels_for(d, next(c for c, e in X.expression_graph(d).items() if e.name == name))
    return X.target_delta(d, mi, chs[0])


def pick(name):
    st.expr_index = [e.name for e in st.expressions].index(name)


def sculpt(name, axis, mm, where, apply=lambda obj: bpy.ops.mfb.expr_apply_sculpt()):
    pick(name)
    bpy.ops.mfb.expr_sculpt()
    obj = next(o for o in bpy.context.scene.objects if "mfb_sculpt_for" in o)
    co = np.zeros(len(obj.data.vertices) * 3, np.float32); obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[where(co), axis] += mm / 1000
    obj.data.vertices.foreach_set("co", co.ravel()); obj.data.update()
    apply(obj)


def key(name):
    """The head's shape key of an expression's channel, as a delta from the basis, in DNA units."""
    d = dna()
    ch = X.channels_for(d, control(name))[0]
    k = next(n for n, c in head["mfb_shape_channels"].items() if c == ch) \
        if ch in head.get("mfb_shape_channels", {}).values() else d.definition.blend_shape_channel_names[ch]
    blocks = head.data.shape_keys.key_blocks
    delta_b = key_positions(blocks[k]) - key_positions(blocks["Basis"])
    return XU._to_dna(XU._space(arm, d), delta_b)


def on_file(name):
    return shape(name, read_dna(bpy.path.abspath(arm["mfb_head_dna"])))


class Layout:
    def __init__(self, log):
        self.log = log
        self.scale_y = 1.0
        self.active = True

    def label(self, text="", icon="NONE"):
        self.log.append(("label", text))

    def operator(self, idname, text="", icon="NONE", **kw):
        self.log.append(("op", idname))
        return NS()

    def template_list(self, *args, **kw):
        self.log.append(("list", args[0]))

    def prop(self, *a, **kw):
        pass

    def box(self):
        return self

    row = column = lambda self, align=False: self


def panel():
    log = []
    L.draw(Layout(log), bpy.context)
    return log


def said(op):
    """What an operator reports as an error, or "" when it runs."""
    try:
        op()
        return ""
    except RuntimeError as exc:
        return str(exc)


def state():
    """All a refused or failed change must leave as it was: the file and its path, the working DNA, the shape keys and
    the layers with their data."""
    path = arm["mfb_head_dna"]
    return (path, Path(path).read_bytes(), dna_bytes(dna()), pose_ui.commits,
            [key_positions(k).tobytes() for k in head.data.shape_keys.key_blocks],
            [(x.name, x.use, x.strength, x.applied_use, x.applied_strength, x.data) for x in arm.mfb_layers],
            sorted(t.name for t in bpy.data.texts))


def raising(*_a, **_k):
    raise ValueError("staged failure")


def staged(module, name, op, fail=raising):
    """Run op with module.name replaced by fail."""
    real = getattr(module, name)
    setattr(module, name, fail)
    try:
        return said(op)
    finally:
        setattr(module, name, real)


def err(a, b):
    return float(np.abs(a - b).max())


try:
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    st.mode = "EXPRESSION"
    st.propagation, st.strength = "KEEP", 1.0
    head = XU._head_mesh(arm)
    mi = int(head["mfb_mesh_index"])
    log = panel()
    check("no layers yet: the box says what makes one", not arm.mfb_layers
          and any("adds a layer" in t for k, t in log if k == "label"))

    base_jaw, base_brow = shape("jawOpen").copy(), shape("browDownL").copy()
    sculpt("jawOpen", 1, -3.0, lambda co: co[:, 2] < np.percentile(co[:, 2], 25))
    jaw1 = shape("jawOpen").copy()
    sculpt("browDownL", 2, 2.0, lambda co: (co[:, 2] > np.percentile(co[:, 2], 80)) & (co[:, 0] > 0.01))
    brow2, jaw2 = shape("browDownL").copy(), shape("jawOpen").copy()
    la = arm.mfb_layers
    check("each Apply Sculpt adds a layer, named after its expression, dated, on at strength 1",
          [x.name for x in la] == ["jawOpen", "browDownL"] and all(x.use and x.strength == 1.0 and x.date for x in la)
          and not L.pending(arm), str([x.name for x in la]))
    ent = L.entries(la[0])
    names = {e["channel"] for e in ent}
    check("the jawOpen layer holds its own shape and the correctives Keep Combinations changed",
          len(names) > 1 and any(e["mesh"] == "head_lod0_mesh" for e in ent), f"{len(names)} channels")
    rebuilt = base_jaw.copy()
    for e in ent:
        if e["mesh"] == "head_lod0_mesh" and e["channel"] == dna().definition.blend_shape_channel_names[
                X.channels_for(dna(), control("jawOpen"))[0]]:
            rebuilt[e["i"]] += e["d"]
    check("... as the difference the sculpt made", err(rebuilt, jaw1) < 1e-5, f"{err(rebuilt, jaw1):.1e}")

    # switch jawOpen off: waits for Apply Layers
    path = arm["mfb_head_dna"]
    la[0].use = False
    log = panel()
    check("a change waits for Apply Layers, the panel says so",
          len(L.pending(arm)) == 1 and err(shape("jawOpen"), jaw2) == 0
          and any("1 change not applied" in t for k, t in log if k == "label") and ("op", "mfb.layers_apply") in log)
    check("Export to Unreal warns while a change isn't applied", "jawOpen" in L.export_warning(arm))
    r = bpy.ops.mfb.layers_apply()
    check("Apply Layers: jawOpen is back as it was before its sculpt, the brow sculpt stays",
          r == {"FINISHED"} and err(shape("jawOpen"), base_jaw) < 1e-4 and err(shape("browDownL"), brow2) < 1e-6,
          f"jaw {err(shape('jawOpen'), base_jaw):.1e}")
    check("... in a new working copy, on the head's shape key too, nothing waiting",
          arm["mfb_head_dna"] != path and err(on_file("jawOpen"), base_jaw) < 1e-4
          and err(key("jawOpen"), base_jaw) < 1e-4 and not L.pending(arm) and not L.export_warning(arm))

    # half strength
    la[0].use, la[0].strength = True, 0.5
    bpy.ops.mfb.layers_apply()
    want = base_jaw + 0.5 * (jaw1 - base_jaw)
    check("strength 0.5: half the sculpt", err(shape("jawOpen"), want) < 1e-4, f"{err(shape('jawOpen'), want):.1e}")

    # revert a change not applied
    la[0].strength, la[1].use = 2.0, False
    r = bpy.ops.mfb.layers_revert()
    check("Revert puts the list back as the face has it", r == {"FINISHED"} and la[0].strength == 0.5
          and la[1].use and not L.pending(arm))

    # merge: the face doesn't change
    before = shape("jawOpen").copy(), shape("browDownL").copy()
    path = arm["mfb_head_dna"]
    arm.mfb_layer_index = 0
    la[1].strength = 0.7
    try:
        bpy.ops.mfb.layers_merge()
        refused = ""
    except RuntimeError as exc:
        refused = str(exc)
    check("Merge Down refuses while a layer has a change not applied", "not applied" in refused and len(la) == 2,
          refused)
    bpy.ops.mfb.layers_revert()
    r = bpy.ops.mfb.layers_merge()
    check("Merge Down: one layer, on at strength 1, the face and the working copy unchanged",
          r == {"FINISHED"} and len(la) == 1 and la[0].name == "jawOpen + browDownL" and la[0].strength == 1.0
          and arm["mfb_head_dna"] == path and err(shape("jawOpen"), before[0]) == 0, la[0].name if la else "")
    la[0].use = False
    bpy.ops.mfb.layers_apply()
    check("the merged layer off: both expressions as before their sculpts (the jaw at the half it had)",
          err(shape("jawOpen"), base_jaw) < 1e-4 and err(shape("browDownL"), base_brow) < 1e-4,
          f"jaw {err(shape('jawOpen'), base_jaw):.1e}, brow {err(shape('browDownL'), base_brow):.1e}")
    la[0].use = True
    bpy.ops.mfb.layers_apply()
    check("... and on again", err(shape("jawOpen"), before[0]) < 1e-4 and err(shape("browDownL"), before[1]) < 1e-4)

    # remove
    r = bpy.ops.mfb.layers_delete()
    check("Remove Layer takes what it adds out of the face, and leaves the list",
          r == {"FINISHED"} and not la and err(shape("jawOpen"), base_jaw) < 1e-4
          and err(on_file("browDownL"), base_brow) < 1e-4)

    # a layer whose channel the head no longer has
    sculpt("jawOpen", 1, -3.0, lambda co: co[:, 2] < np.percentile(co[:, 2], 25))
    ent = L.entries(la[0])
    ent.append({"mesh": "head_lod0_mesh", "channel": "not_a_channel", "i": np.array([1, 2]),
                "d": np.ones((2, 3), np.float32)})
    L._put(la[0], [{**e, "d": e["d"].ravel()} for e in ent])
    la[0].use = False
    bpy.ops.mfb.layers_apply()
    check("a part that no longer fits is left out, and the status says so",
          "1 part no longer fit" in st.status and err(shape("jawOpen"), base_jaw) < 1e-4, st.status)

    # what the layers add isn't on the armature, which Blender copies each time a bone moves (15 MB for this layer)
    text = la[0].data
    check("a layer's data is on a datablock of its own, not on the armature", "entries" not in la[0]
          and isinstance(text, bpy.types.Text) and not text.use_fake_user and text.users == 1
          and len(bpy.data.texts) == 1, f"{text.users} users, {len(bpy.data.texts)} texts")
    twin = arm.copy()                       # as Shift+D does
    L._put(twin.mfb_layers[0], [{**e, "d": e["d"].ravel()} for e in ent[:1]])
    check("a duplicated armature's layers share the data, until one is changed", text.users == 1
          and len(L.entries(la[0])) == len(ent) and len(L.entries(twin.mfb_layers[0])) == 1)
    L._remove(twin, 0)
    bpy.data.objects.remove(twin)
    check("a layer's data goes with it", list(bpy.data.texts) == [text], str(list(bpy.data.texts)))

    # a small move survives being faded and put back
    d = dna()
    flat = np.nonzero(np.abs(shape("jawOpen")).max(1) == 0)[0][:3]
    small = arm.mfb_layers.add()
    channel = d.definition.blend_shape_channel_names[X.channels_for(d, control("jawOpen"))[0]]
    L._put(small, [{"mesh": "head_lod0_mesh", "channel": channel, "i": flat, "d": np.full(9, 1.5e-5, np.float32)}])
    for factor in (1.0, -0.5, 0.5):
        L.add_to_dna(d, [(small, factor)])
    back = shape("jawOpen")[flat]
    L.add_to_dna(d, [(small, -1.0)])
    check("a layer faded, then put back at its strength, gives back its small moves too",
          err(back, np.full((3, 3), 1.5e-5)) < 1e-9 and not shape("jawOpen")[flat].any(), str(back[0]))
    for _step in range(200):
        L.add_to_dna(d, [(small, 0.005)])
    back = shape("jawOpen")[flat]
    check("... and in 200 small steps", err(back, np.full((3, 3), 1.5e-5)) < 1e-9, str(back[0]))
    L.add_to_dna(d, [(small, -1.0)])

    # damaged data: numpy would move the last vertex for -1, and every vertex for a single move
    whole = dna_bytes(d)
    why = []
    for i, n in (([-1, 5], 6), ([4, 5], 3)):
        L._put(small, [{"mesh": "head_lod0_mesh", "channel": channel, "i": i, "d": np.ones(n, np.float32)}])
        small.strength = 0.5
        why.append(said(bpy.ops.mfb.layers_apply))
        small.strength = 1.0
    check("a layer whose data is damaged is refused, nothing changes",
          all("is damaged" in w for w in why) and dna_bytes(dna()) == whole, str(why))
    pose_ui.replace_dna(arm, "head", d)
    L._remove(arm, len(la) - 1)

    # Merge Down keeps what a layer that is off holds
    sculpt("browDownL", 2, 2.0, lambda co: (co[:, 2] > np.percentile(co[:, 2], 80)) & (co[:, 0] > 0.01))
    arm.mfb_layer_index = 0                 # jawOpen, off; browDownL, on
    was = state()
    why = said(bpy.ops.mfb.layers_merge)
    check("Merge Down refuses a layer that is off: merging would lose it", "jawOpen is off or" in why
          and state() == was, why)
    la[1].use = False
    bpy.ops.mfb.layers_apply()
    was = state()
    why = said(bpy.ops.mfb.layers_merge)
    check("... and two that are off", "jawOpen and browDownL are off" in why and state() == was, why)
    la[0].use = la[1].use = True
    bpy.ops.mfb.layers_apply()
    la[1].strength = 0.0
    bpy.ops.mfb.layers_apply()
    was = state()
    why = said(bpy.ops.mfb.layers_merge)
    check("... and one that is on at strength 0", la[1].use and la[1].applied_use and la[1].applied_strength == 0
          and "browDownL is off or at strength 0" in why and state() == was, why)
    la[0].use, la[1].strength = False, 1.0
    bpy.ops.mfb.layers_apply()

    # a baked character
    la[0].use = True
    arm.mfb_layer_index = 1
    was = state()
    arm[rig.PROP_BAKE] = True
    why = [said(op) for op in (bpy.ops.mfb.layers_apply, bpy.ops.mfb.layers_delete)]
    arm.mfb_layer_index = 0
    bpy.ops.mfb.layers_revert()             # only the list
    why.append(said(bpy.ops.mfb.layers_merge))
    del arm[rig.PROP_BAKE]
    la[0].use = True
    check("a baked character: Apply Layers, Remove Layer and Merge Down refuse, nothing changes",
          all("Un-bake" in w for w in why) and state() == was, str(why))

    # a head that isn't the DNA's any more
    arm.mfb_layer_index = 1
    second = head.copy()
    bpy.context.scene.collection.objects.link(second)
    why = [said(op) for op in (bpy.ops.mfb.layers_apply, bpy.ops.mfb.layers_delete)]
    bpy.data.objects.remove(second)
    check("two LOD 0 heads: Apply Layers and Remove Layer refuse, nothing changes",
          all("2 LOD 0 head meshes" in w for w in why) and state() == was, str(why))
    kept, moved = head.data, head.data.copy()
    head.data = moved
    moved.name = "head_lod0_mesh.001"
    bpy.context.view_layer.objects.active = head
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.sort_elements(type="REVERSE", elements={"VERT"})
    bpy.ops.object.mode_set(mode="OBJECT")
    was = state()
    why = [said(op) for op in (bpy.ops.mfb.layers_apply, bpy.ops.mfb.layers_delete)]
    check("a head after Mesh > Sort Elements: both refuse, nothing changes",
          all("another vertex order" in w for w in why) and state() == was, str(why))
    head.data = kept
    bpy.data.meshes.remove(moved)

    # a failure before the working copy is written gives everything back, one after it keeps the change
    was = state()
    real_set, calls = X.set_target_delta, []

    def second_fails(*args, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("staged failure")
        real_set(*args, **kw)
    why = [staged(X, "set_target_delta", bpy.ops.mfb.layers_apply, second_fails),
           staged(pose_ui, "write_dna", bpy.ops.mfb.layers_apply),
           staged(pose_ui, "write_dna", bpy.ops.mfb.layers_delete)]
    check("a failure on the second shape, or writing the file, gives everything back", len(calls) == 2
          and all("nothing changed: staged failure" in w for w in why) and state() == was, str(why))
    commits = pose_ui.commits
    why = staged(XU, "_refresh", bpy.ops.mfb.layers_apply)
    check("a failure once the file is written: Apply Layers keeps the change, in the file, the DNA, the keys, the list",
          "saved to the working copy" in why and pose_ui.commits == commits + 1 and not L.pending(arm)
          and err(shape("jawOpen"), jaw1) < 1e-4 and err(on_file("jawOpen"), jaw1) < 1e-4
          and err(key("jawOpen"), jaw1) < 1e-4, why)
    why = staged(XU, "_refresh", bpy.ops.mfb.layers_delete)
    check("... and Remove Layer too", "saved to the working copy" in why and [x.name for x in la] == ["jawOpen"]
          and err(shape("browDownL"), base_brow) < 1e-4 and err(on_file("browDownL"), base_brow) < 1e-4, why)

    # recording an edit
    brow = (1, 2.0, lambda co: (co[:, 2] > np.percentile(co[:, 2], 80)) & (co[:, 0] > 0.01))
    was = [x.name for x in la], len(bpy.data.texts)
    why = staged(L, "_put", lambda: sculpt("browDownL", *brow))
    check("a layer whose data can't be stored isn't left in the list, the edit stays and the status says so",
          not why and ([x.name for x in la], len(bpy.data.texts)) == was and "no edit layer was recorded" in st.status
          and err(shape("browDownL"), base_brow) > 1e-3, st.status)
    without = shape("browDownL").copy()

    def commit(obj):                        # what Apply Sculpt runs, without the traceback an operator prints
        c = control("browDownL")
        XU._apply_and_commit(bpy.context, arm, [c], {c: XU._sculpt_world(obj, head, positions(obj.data), arm)},
                             lambda *_: "sculpted")
    commits = pose_ui.commits
    why = staged(XU, "_refresh", lambda: sculpt("browDownL", *brow, apply=commit))
    with_it = shape("browDownL").copy()
    check("a sculpt saved before something else failed has its layer", "saved to the working copy" in why
          and pose_ui.commits == commits + 1 and [x.name for x in la] == ["jawOpen", "browDownL"]
          and err(with_it, without) > 1e-3, why)
    for o in [o for o in bpy.context.scene.objects if "mfb_sculpt_for" in o]:
        bpy.data.objects.remove(o)          # a failed Apply Sculpt keeps the sculpt mesh
    arm.mfb_layer_index = 1
    bpy.ops.mfb.layers_delete()
    check("... which takes it out", err(shape("browDownL"), without) < 1e-4 and len(la) == 1)

    # data deleted from the file (in the Text Editor)
    la.add().name = "gone"
    was = state()
    la[1].strength = 0.5
    why = said(bpy.ops.mfb.layers_apply)
    la[1].strength = 1.0
    check("a layer whose data was deleted: Apply Layers refuses and names it", "what gone adds was deleted" in why
          and state() == was, why)
    arm.mfb_layer_index = 1
    r = bpy.ops.mfb.layers_delete()
    check("... and Remove Layer takes it off the list, the face as it was", r == {"FINISHED"} and len(la) == 1
          and state()[:4] == was[:4] and "the face keeps its shape" in st.status, st.status)

    # Export to Unreal warns only when it writes the head
    la[0].use = False
    exp = out / "export"
    grid = bpy.data.objects.new("Garment", bpy.data.meshes.new("Garment"))
    grid.data.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
    grid.vertex_groups.new(name=arm.data.bones[0].name).add([0, 1, 2], 1.0, "REPLACE")
    grid.modifiers.new("Armature", "ARMATURE").object = arm
    bpy.context.scene.collection.objects.link(grid)
    from mfb.blender import export_ue
    only = export_ue.export_unreal(bpy.context, arm, exp / "garment", selected=[grid]).warnings
    both = export_ue.export_unreal(bpy.context, arm, exp / "head", selected=[grid, head], animation=False).warnings
    check("a garment exported alone has no warning about the layers, with the head it has one",
          not any("Edit Layers" in w for w in only) and sum("Edit Layers" in w for w in both) == 1, f"{only} / {both}")
    bpy.data.objects.remove(grid)
    bpy.ops.mfb.layers_apply()

    # undo gives back the list with the working copy it belongs to
    name, path = arm.name, arm["mfb_head_dna"]
    bpy.ops.ed.undo_push(message="Before Apply Layers")
    arm.mfb_layers[0].use = True
    bpy.ops.mfb.layers_apply()
    on = err(shape("jawOpen"), base_jaw)
    bpy.ops.ed.undo_push(message="Apply Layers")
    bpy.ops.ed.undo()
    arm = bpy.data.objects[name]            # every reference to Blender data is stale after an undo
    head = XU._head_mesh(arm)
    check("Ctrl+Z gives back the list and the working copy together", on > 1e-4 and not arm.mfb_layers[0].use
          and arm["mfb_head_dna"] == path and err(shape("jawOpen"), base_jaw) < 1e-4,
          f"{arm['mfb_head_dna'] == path}, {err(shape('jawOpen'), base_jaw):.1e}")

    # the layers are in the .blend file
    name = arm.name
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(out / "edit_layers_test.blend"))
    arm = bpy.data.objects[name]
    check("the layers are saved with the .blend file", len(arm.mfb_layers) == 1 and not arm.mfb_layers[0].use
          and len(L.entries(arm.mfb_layers[0])) == len(ent) and len(bpy.data.texts) == 1)
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")

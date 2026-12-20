"""Headless test of Edit Layers (#88) in the Expression Editor.

blender -b --factory-startup --python tests/blender_edit_layers_test.py -- <template.dna> <out_dir>

Two sculpts make two layers. Switching one off, fading it, reverting a change, merging and removing are each checked
against the blend shapes the working copy holds, the head's shape keys and the file written.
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
from mfb.blender import edit_layers as L, expression_ui as XU, pose_ui  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.blender.meshio import key_positions  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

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


def sculpt(name, axis, mm, where):
    pick(name)
    bpy.ops.mfb.expr_sculpt()
    obj = next(o for o in bpy.context.scene.objects if "mfb_sculpt_for" in o)
    co = np.zeros(len(obj.data.vertices) * 3, np.float32); obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[where(co), axis] += mm / 1000
    obj.data.vertices.foreach_set("co", co.ravel()); obj.data.update()
    bpy.ops.mfb.expr_apply_sculpt()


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
          and len(L.entries(arm.mfb_layers[0])) == len(ent))
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")

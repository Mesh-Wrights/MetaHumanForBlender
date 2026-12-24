"""Headless test of Groom Check (groom/check.py): the lines it lists, Select, the limits, and Export Groom running it.

"C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup --python-exit-code 1 \
    --python tests/blender_groom_check_test.py -- <out_dir> [<archetype DNA folder>]

Part 1 needs no Epic data: a scalp patch with UVs and hair made to have each problem. Part 2, with the archetype
folder: a character's LOD 0 head and body as the skin, for hair with no Surface and hair on the head.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = (Path(args[0]) if args else ROOT / "tests/out/groom_check").resolve()
OUT.mkdir(parents=True, exist_ok=True)
ARCH = args[1] if len(args) > 1 else ""
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def f(x, y):
    return 1.6 + 0.2 * math.cos(x * 4) * math.cos(y * 4)


def make_scalp():
    """A 20 x 20 cm curved patch facing up, UV = (x, y) mapped to [0, 1] (as the Groom Exporter's test)."""
    n = 21
    verts, uvs = [], []
    for j in range(n):
        for i in range(n):
            u, v = i / (n - 1), j / (n - 1)
            x, y = -0.1 + 0.2 * u, -0.1 + 0.2 * v
            verts.append((x, y, f(x, y)))
            uvs.append((u, v))
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    me = bpy.data.meshes.new("scalp")
    me.from_pydata(verts, [], faces)
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uv.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = bpy.data.objects.new("scalp", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, verts


def make_hair(name, strands, radius=0.00005, surface=None):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([len(s) for s in strands])
    cd.position_data.foreach_set("vector", np.array([p for s in strands for p in s], np.float32).ravel())
    if radius is not None:
        ra = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
        ra.data.foreach_set("value", np.full(len(cd.points), radius, np.float32))
    elif cd.attributes.get("radius") is not None:
        cd.attributes.remove(cd.attributes["radius"])
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    if surface is not None:
        cd.surface = surface
        cd.surface_uv_map = "UVMap"
    return ob


def up(root, n=6, step=0.01, lean=0.002):
    return [(root[0] + lean * k, root[1], root[2] + step * k) for k in range(n)]


def lines():
    st = bpy.context.scene.mfb_groom_check
    return {ln.check: ln for ln in st.lines}


def strands_of(index_name, obj_name):
    from mfb.groom import check as C
    st = bpy.context.scene.mfb_groom_check
    i = [ln.check for ln in st.lines].index(index_name)
    got = C._STRANDS[st.token][i].get(obj_name)
    return None if got is None else got[0].tolist()


reset_scene()
import mfb  # noqa: E402
mfb.register()
from mfb.groom import check as C  # noqa: E402
from mfb.core import groom_check as G  # noqa: E402

# --------------------------------------------------------------------------- part 1: a scalp patch
scalp, sv = make_scalp()
grid = 21
at = lambda i, j: sv[j * grid + i]                                      # noqa: E731
good = [up(at(i, j)) for i, j in ((5, 5), (8, 12), (12, 8), (14, 14), (10, 6))]
x0, y0, z0 = at(10, 10)
dip = [(x0 + 0.004 * k, y0, f(x0 + 0.004 * k, y0) - (0.0 if k == 0 else 0.004)) for k in range(6)]  # 4 mm under
floating = up((at(6, 14)[0], at(6, 14)[1], at(6, 14)[2] + 0.01))       # the root 1 cm off the skin
hair = make_hair("hair_main", good + [dip, floating], surface=scalp)
fuzz_ok = [[at(i, j), (at(i, j)[0], at(i, j)[1], at(i, j)[2] + 0.0015), (at(i, j)[0], at(i, j)[1], at(i, j)[2] + 0.003)]
           for i, j in ((4, 4), (5, 4), (6, 4))]
r = at(7, 4)
fuzz_off = [[(r[0], r[1], r[2] + 0.002 + 0.0015 * k) for k in range(3)]]   # the root 2 mm off: too far for short hair
fuzz = make_hair("fuzz", fuzz_ok + fuzz_off, surface=scalp)
long_strand = [(0.3, 0.0, 1.0 + 0.001 * k) for k in range(300)]
long_hair = make_hair("long_hair", [long_strand, [(0.3, 0.1, 1.0)], [(0.3, 0.2, 1.0)] * 3], radius=None)
guides = make_hair("lonely_guides", [up(at(9, 9), 4)], surface=scalp)

s = bpy.context.scene.mfb_groom
bpy.ops.mfb.groom_refresh()
for it in s.items:
    it.include = True
    it.group_id = 0
    it.group_name = "hair"
gi = next(it for it in s.items if it.obj == guides)
gi.guides, gi.group_id, gi.group_name = True, 5, "guides"

before = {o.name: (np.array([p.position[:] for p in o.data.points]), sorted(a.name for a in o.data.attributes))
          for o in (hair, fuzz, long_hair, guides)}
r = bpy.ops.mfb.groom_check()
L = lines()
check("Check runs and lists the eight checks", r == {"FINISHED"} and list(L) == [c for c, _ in G.CHECKS], list(L))
check("Groups: the guides alone in group 5 are an error", L["GROUPS"].level == "ERROR"
      and "Group 5 holds guides only" in L["GROUPS"].text, L["GROUPS"].text)
check("Strands and points: the 300-point strand, selected by Select", L["COUNTS"].level == "WARNING"
      and "more than 255 points" in L["COUNTS"].text and strands_of("COUNTS", "long_hair") == [0], L["COUNTS"].text)
check("Strand shape: one point and no length", "1 strand with one point" in L["SHAPE"].text
      and "no length" in L["SHAPE"].text and strands_of("SHAPE", "long_hair") == [1, 2], L["SHAPE"].text)
roots_text = L["ROOTS"].text
check("Roots: the floating root (1 cm) and the short hair's 2 mm root; the rest on the scalp",
      L["ROOTS"].level == "WARNING" and strands_of("ROOTS", "hair_main") == [6] and strands_of("ROOTS", "fuzz") == [3]
      and "hair_main: 1 root of 7 farther than 4.00 mm" in roots_text and "short hair" in roots_text, roots_text)
check("Roots: hair with no Surface and no character is not measured, and says why",
      "long_hair not measured: it has no Surface and the scene has no character" in roots_text)
check("Under the skin: the dipping strand, about 4 mm deep", L["UNDER"].level == "WARNING"
      and strands_of("UNDER", "hair_main") == [5] and "under scalp" in L["UNDER"].text
      and strands_of("UNDER", "fuzz") is None, L["UNDER"].text)
check("Width: no radius attribute", L["WIDTH"].level == "WARNING" and "long_hair" in L["WIDTH"].text
      and "0.10 mm" in L["WIDTH"].text, L["WIDTH"].text)
check("Root UVs: the hair without a surface", L["ROOT_UV"].level == "WARNING"
      and [o.name for o in bpy.context.scene.mfb_groom_check.lines[6].objects] == ["long_hair"], L["ROOT_UV"].text)
check("Size: fine at Scale 100 in metres", L["SIZE"].level == "OK", L["SIZE"].text)
after = {o.name: (np.array([p.position[:] for p in o.data.points]), sorted(a.name for a in o.data.attributes))
         for o in (hair, fuzz, long_hair, guides)}
check("Check changes nothing in the hair", all(np.array_equal(before[k][0], after[k][0]) and before[k][1] == after[k][1]
                                               for k in before))

# --- the limits
st = bpy.context.scene.mfb_groom_check
st.root_mm, st.short_root_mm, st.under_mm = 20.0, 5.0, 10.0
bpy.ops.mfb.groom_check()
L = lines()
check("Limits: wider root and depth limits pass the floating root and the dip",
      strands_of("ROOTS", "hair_main") is None and strands_of("ROOTS", "fuzz") is None
      and strands_of("UNDER", "hair_main") is None, L["ROOTS"].text + " | " + L["UNDER"].text)
st.property_unset("root_mm"), st.property_unset("short_root_mm"), st.property_unset("under_mm")
st.max_points = 100
bpy.ops.mfb.groom_check()
check("Limits: Points per Strand", "more than 100 points" in lines()["COUNTS"].text
      and "cuts" not in lines()["COUNTS"].text, lines()["COUNTS"].text)
st.property_unset("max_points")
s.unit_scale = 1.0
bpy.ops.mfb.groom_check()
check("Size: Scale 1 in a metre scene writes the hair 100 times too small", lines()["SIZE"].level == "WARNING"
      and "Scale 100" in lines()["SIZE"].text, lines()["SIZE"].text)
s.unit_scale = 100.0

# --- Select
bpy.ops.mfb.groom_check()
i = [ln.check for ln in st.lines].index("UNDER")
r = bpy.ops.mfb.groom_check_select(index=i)
sel = hair.data.attributes.get(".selection")
mask = np.zeros(len(hair.data.curves), bool)
if sel is not None and sel.domain == "CURVE":
    sel.data.foreach_get("value", mask)
check("Select: the dipping strand of hair_main, in Curves Sculpt Mode",
      r == {"FINISHED"} and hair.mode == "SCULPT_CURVES" and bpy.context.view_layer.objects.active == hair
      and np.flatnonzero(mask).tolist() == [5] and hair.data.selection_domain == "CURVE", (hair.mode, mask))
bpy.ops.object.mode_set(mode="OBJECT")
i = [ln.check for ln in st.lines].index("WIDTH")
r = bpy.ops.mfb.groom_check_select(index=i)
check("Select: a line without strands selects its objects", r == {"FINISHED"} and long_hair.select_get()
      and not hair.select_get() and long_hair.mode == "OBJECT")
i = [ln.check for ln in st.lines].index("ROOTS")
C._STRANDS.clear()                                         # as after reopening the file
r = bpy.ops.mfb.groom_check_select(index=i)
check("Select after the strands are gone: the objects, in Object Mode", r == {"FINISHED"} and hair.select_get()
      and fuzz.select_get() and hair.mode == "OBJECT")

# --- the panel draws the result (a layout that records what it is given: no window in the background)
class Layout:
    def __init__(self, log):
        self.log = log

    def __getattr__(self, name):
        def call(*a, **kw):
            self.log.append((name, a, kw))
            return Layout(self.log)
        return call

    def __setattr__(self, name, value):
        if name == "log":
            object.__setattr__(self, name, value)


drawn = []
st.show_limits = True
from mfb.groom import ui as GU  # noqa: E402
GU.MFB_PT_groom.draw(type("P", (), {"layout": Layout(drawn)})(), bpy.context)
texts = [kw.get("text", "") for name, a, kw in drawn if name == "label"]
ops = [a[0] for name, a, kw in drawn if name == "operator"]
check("The Groom Exporter panel draws Check, its limits and the lines, with Select",
      "mfb.groom_check" in ops and "mfb.groom_check_select" in ops and ops.index("mfb.groom_check") <
      ops.index("mfb.groom_export") and any("Under the skin" == t for t in texts)
      and any(a[1] == "root_mm" for name, a, kw in drawn if name == "prop" and len(a) > 1), texts[:6])
st.show_limits = False

# --- Export Groom runs the check
bad = OUT / "guides_alone.abc"
try:
    bpy.ops.mfb.groom_export(filepath=str(bad))
    refused = ""
except RuntimeError as exc:
    refused = str(exc)
check("Export refuses guides alone as before, and its check is kept for the panel",
      "only guide curves" in refused and not bad.exists() and st.at_export and lines()["GROUPS"].level == "ERROR",
      refused)
gi.group_id, gi.group_name = 0, "hair"
abc = OUT / "checked.abc"
try:
    r = bpy.ops.mfb.groom_export(filepath=str(abc))
except RuntimeError as exc:
    r = str(exc)
check("Export with warnings writes the file and keeps its check", r == {"FINISHED"} and abc.exists()
      and st.at_export and lines()["GROUPS"].level == "OK" and lines()["ROOTS"].level == "WARNING",
      f"{r} {abc.exists()} {st.at_export} {lines()['GROUPS'].text}")

# --- hair the view layer doesn't evaluate would be measured without its modifiers: refused by name, as the export does


def said(fn):
    """What an operator refused with; "" when it finished."""
    try:
        fn()
    except RuntimeError as exc:
        return str(exc).strip()
    return ""


fuzz.hide_viewport = True                                  # the monitor icon in the Outliner
bpy.context.view_layer.update()
msg = said(bpy.ops.mfb.groom_check)
check("Check refuses hair that is disabled in viewports, naming it and the switch",
      "fuzz" in msg and "Disable in Viewports" in msg and "Traceback" not in msg and "couldn't run" not in msg,
      msg[-200:] or "it ran")
fuzz.hide_viewport = False
aside = bpy.data.collections.new("Aside")
bpy.context.scene.collection.children.link(aside)
aside.objects.link(fuzz)
bpy.context.scene.collection.objects.unlink(fuzz)
bpy.context.view_layer.layer_collection.children["Aside"].exclude = True     # the collection's checkbox
bpy.context.view_layer.update()
msg = said(bpy.ops.mfb.groom_check)
check("Check refuses hair in an excluded collection, naming it and the collection's checkbox",
      "fuzz" in msg and "collection" in msg and "Traceback" not in msg and "couldn't run" not in msg,
      msg[-200:] or "it ran")
bpy.context.view_layer.layer_collection.children["Aside"].exclude = False
bpy.context.view_layer.update()
msg = said(bpy.ops.mfb.groom_check)
check("... and checks it again once the view layer has it", msg == "" and not st.at_export
      and "fuzz" in lines()["ROOTS"].text, msg[-200:] or lines()["ROOTS"].text)

# --- hair deleted since Refresh: its row still holds the object, but it is not exported, so not checked
for o in bpy.context.view_layer.objects:
    o.select_set(o == long_hair)
bpy.context.view_layer.objects.active = long_hair
bpy.ops.object.delete()
msg = said(bpy.ops.mfb.groom_check)
found = " | ".join(ln.text for ln in st.lines)
check("Check leaves out hair deleted since Refresh, and takes its row off the list",
      msg == "" and "long_hair" in bpy.data.objects and "long_hair" not in found
      and "long_hair" not in [it.name for it in s.items] and len(s.items) == 3, (msg[-200:], found[:300]))

# --------------------------------------------------------------------------- part 2: a character's skin
if ARCH:
    from mfb.blender import bind  # noqa: E402
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
    reset_scene()
    scan = scan_folder(ARCH)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="C", blend_shapes=False,
                                   materials=False))
    arm = res["armatures"]["body"]
    head = bind.character_mesh(arm, "head")
    body = bind.character_mesh(arm, "body")
    bpy.context.view_layer.update()
    me = head.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    mw = head.matrix_world
    top = sorted(me.vertices, key=lambda v: -(mw @ v.co).z)[:40:4]       # the crown
    out_strands, in_strand = [], None
    for v in top:
        p, n = mw @ v.co, (mw.to_3x3() @ v.normal).normalized()
        out_strands.append([tuple(p + n * 0.01 * k) for k in range(5)])
    p, n = mw @ top[0].co, (mw.to_3x3() @ top[0].normal).normalized()
    in_strand = [tuple(p - n * 0.01 * k) for k in range(5)]              # into the head, 4 cm
    head.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    loose = make_hair("crown_loose", out_strands + [in_strand])
    on_head = make_hair("crown_on_head", out_strands)
    on_head.data.surface = head
    on_head.data.surface_uv_map = head.data.uv_layers.active.name if head.data.uv_layers.active else ""
    s = bpy.context.scene.mfb_groom
    bpy.ops.mfb.groom_refresh()
    for it in s.items:
        it.include, it.group_id, it.group_name = True, 0, "hair"
    bpy.ops.mfb.groom_check()
    L = lines()
    check("Character: hair with no Surface is measured against the LOD 0 head and body; roots on the crown",
          strands_of("ROOTS", "crown_loose") is None and "crown_loose" in L["ROOTS"].text, L["ROOTS"].text)
    check("Character: the strand into the head is under the skin, 4 cm deep",
          strands_of("UNDER", "crown_loose") == [len(out_strands)] and body.name in L["UNDER"].text
          and head.name in L["UNDER"].text and "up to 39." in L["UNDER"].text, L["UNDER"].text)
    check("Character: hair on the head is fine, measured against its head (roots) and head and body (depth)",
          strands_of("ROOTS", "crown_on_head") is None and strands_of("UNDER", "crown_on_head") is None
          and L["ROOT_UV"].level == "WARNING" and L["ROOT_UV"].objects[0].name == "crown_loose", L["ROOT_UV"].text)
else:
    print("(part 2 skipped: no archetype DNA folder given)")

print(f"\n{sum(results)}/{len(results)} checks passed")
mfb.unregister()
if not all(results):
    sys.exit(1)

"""Headless test of Physics Guides (groom/guides.py): Make Guides, Write and Clear Guide Weights, and what Export Groom
writes for them. No Epic data.

"C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup \
    --python tests/blender_groom_guides_test.py -- <out_dir>

Builds a scalp patch with four tufts of hair and an eyebrow object, makes guides, writes guide weights, exports, and
reads the Alembic file back with the small Ogawa reader (tests/_abc_reader.py): groom_closest_guides must hold the
groom_id of the right guides in the file and groom_guide_weights the stored weights, both uniform float32[3].
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _abc_reader import Alembic  # noqa: E402
from _testutil import reset_scene  # noqa: E402

OUT = (Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1
       else ROOT / "tests/out/groom_guides").resolve()
OUT.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def refused(fn, *words):
    """Run an operator that should refuse: True when it raised an error naming all the words."""
    try:
        fn()
    except RuntimeError as exc:
        ok = all(w in str(exc) for w in words)
        if not ok:
            print("   refusal said:", exc)
        return ok
    return False


def make_scalp():
    n = 11
    verts, uvs = [], []
    for j in range(n):
        for i in range(n):
            u, v = i / (n - 1), j / (n - 1)
            x, y = -0.1 + 0.2 * u, -0.1 + 0.2 * v
            verts.append((x, y, 1.6 + 0.2 * math.cos(x * 4) * math.cos(y * 4)))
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
    return ob


def make_hair(name, strands, surface=None, radius=0.00004):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([len(s) for s in strands])
    pos = np.concatenate(strands).astype(np.float32)
    cd.position_data.foreach_set("vector", pos.ravel())
    ra = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.full(len(pos), radius, np.float32))
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    if surface is not None:
        cd.surface = surface
        cd.surface_uv_map = "UVMap"
    return ob


def select(*objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


reset_scene()
import mfb  # noqa: E402
mfb.register()
from mfb.core import groom_guides as core  # noqa: E402
from mfb.groom import guides as gg  # noqa: E402

rng = np.random.default_rng(3)
scalp = make_scalp()
centres = np.array([[-0.05, -0.05], [0.05, -0.05], [-0.05, 0.05], [0.05, 0.05]])
dirs = np.array([[0.3, 0, -1], [-0.3, 0, -1], [0, 0.3, -1], [0.2, 0.2, -1.]])
strands, tuft = [], []
for c, (ctr, d) in enumerate(zip(centres, dirs)):
    for _ in range(40):
        xy = ctr + rng.normal(0, 0.006, 2)
        root = np.array([xy[0], xy[1], 1.6 + 0.2 * math.cos(xy[0] * 4) * math.cos(xy[1] * 4)])
        dd = (d + rng.normal(0, 0.03, 3)) / np.linalg.norm(d)
        strands.append(root + np.linspace(0, 0.2, 10)[:, None] * dd)
        tuft.append(c)
tuft = np.array(tuft)
hair = make_hair("hair", strands, scalp)
brows = make_hair("Eyebrows", [np.array([[x, -0.09, 1.7], [x + 0.005, -0.09, 1.701], [x + 0.01, -0.09, 1.702]])
                               for x in np.linspace(-0.04, 0.04, 20)], scalp)

s = bpy.context.scene.mfb_groom
gs = bpy.context.scene.mfb_groom_guides
bpy.ops.mfb.groom_refresh()
for it in s.items:
    it.group_id, it.group_name = (5, "scalp") if it.obj == hair else (9, "brows")

check("the Physics Guides panel is a sub-panel of the Groom Exporter",
      getattr(bpy.types, "MFB_PT_groom_guides", None) is not None
      and bpy.types.MFB_PT_groom_guides.bl_parent_id == "MFB_PT_groom")
check("Make Guides, Write and Clear Guide Weights can be undone", all(
    "UNDO" in getattr(bpy.types, c).bl_options for c in (
        "MFB_OT_groom_make_guides", "MFB_OT_groom_write_guide_weights", "MFB_OT_groom_clear_guide_weights")))

# --- only brows selected: refused, nothing made
select(brows)
n_obj = len(bpy.data.objects)
check("Make Guides on brows alone is refused and makes nothing",
      refused(bpy.ops.mfb.groom_make_guides, "Brows, Lashes and Fuzz") and len(bpy.data.objects) == n_obj)

# --- Make Guides: a total of 4, 8 points each; the brows are left out
gs.mode, gs.total, gs.points, gs.write_weights = "TOTAL", 4, 8, False
select(hair, brows, active=hair)
r = bpy.ops.mfb.groom_make_guides()
g = bpy.data.objects.get("hair_guides")
check("Make Guides finishes and makes hair_guides", r == {"FINISHED"} and g is not None)
check("the brows are left out by default", bpy.data.objects.get("Eyebrows_guides") is None)
check("4 guides of 8 points", g is not None and len(g.data.curves) == 4 and len(g.data.points) == 32,
      g and (len(g.data.curves), len(g.data.points)))
check("the guides are parented to the hair, on its surface",
      g.parent == hair and g.data.surface == scalp and g.data.surface_uv_map == "UVMap")
check("hair and guides name each other", hair.get(gg.GUIDES) == g and g.get(gg.GUIDES_FOR) == hair)
gi = next((it for it in s.items if it.obj == g), None)
check("the guides are listed as guides with the hair's group ID and name",
      gi is not None and gi.guides and gi.group_id == 5 and gi.group_name == "scalp",
      gi and (gi.guides, gi.group_id, gi.group_name))
dg = bpy.context.evaluated_depsgraph_get()
gsz, gpos, _ = gg.read_strands(g, dg)
groots = gpos.reshape(4, 8, 3)[:, 0]
hroots = np.array([st[0] for st in strands])
near = [int(tuft[np.argmin(np.linalg.norm(hroots - r_, axis=1))]) for r_ in groots]
on_root = all(np.min(np.linalg.norm(hroots - r_, axis=1)) < 1e-5 for r_ in groots)
check("one guide per tuft, each rooted on one of its strands' roots", sorted(near) == [0, 1, 2, 3] and on_root, near)
tips_ok = all(np.linalg.norm(gpos.reshape(4, 8, 3)[k, -1, :2] - (centres[near[k]] + 0.2 * dirs[near[k], :2]
                                                                / np.linalg.norm(dirs[near[k]]))) < 0.02
              for k in range(4))
check("each guide runs through the middle of its tuft (tip within 2 cm)", tips_ok)

# --- making again replaces the same object
old_data = g.data.name
gs.total = 3
bpy.ops.mfb.groom_make_guides()
check("Make Guides again replaces the guides object's curves (no second object, old curves removed)",
      bpy.data.objects.get("hair_guides.001") is None and len(g.data.curves) == 3
      and bpy.data.hair_curves.get(old_data) is None,
      (len(g.data.curves), g.data.name))

# --- density: guides per cm2 of the roots' area
gs.mode, gs.per_cm2 = "DENSITY", 0.5
bpy.ops.mfb.groom_make_guides()
starts = np.cumsum([0] + [len(st) for st in strands])[:-1]
hs, hp, _ = gg.read_strands(hair, bpy.context.evaluated_depsgraph_get())
want = core.guide_count(len(hs), core.root_area(hp[starts]) * 100 * 100, per_cm2=0.5)
check("Per cm2: guides = density x root area (in cm2)", len(g.data.curves) == want and 2 <= want <= 60,
      (len(g.data.curves), want))

# --- include brows on request
gs.mode, gs.total, gs.include_rare = "TOTAL", 4, True
select(brows)
bpy.ops.mfb.groom_make_guides()
bg = bpy.data.objects.get("Eyebrows_guides")
check("Brows, Lashes and Fuzz on: the brows get guides too", bg is not None and len(bg.data.curves) == 4)
bi = next((it for it in s.items if it.obj == bg), None)
check("the brows' guides take the brows' group", bi is not None and bi.guides and bi.group_id == 9)
gs.include_rare = False

# --- guides from 4 again, with weights
gs.total, gs.write_weights = 4, True
select(hair)
bpy.ops.mfb.groom_make_guides()
check("Write Guide Weights with Make Guides stores the attributes", gg.has_weights(hair))
n = len(hair.data.curves)
ids = np.zeros(n * 3, np.float32)
hair.data.attributes[gg.IDS_ATTR].data.foreach_get("vector", ids)
ids = ids.reshape(n, 3).astype(int)
w = np.zeros(n * 3, np.float32)
hair.data.attributes[gg.WEIGHTS_ATTR].data.foreach_get("vector", w)
w = w.reshape(n, 3)
gsz, gpos, _ = gg.read_strands(g, bpy.context.evaluated_depsgraph_get())
groots = gpos.reshape(-1, 8, 3)[:, 0]
own = np.array([int(np.argmin(np.linalg.norm(groots - st[0], axis=1))) for st in strands])
check("weights: three guides per strand, in range, adding up to 1",
      ids.min() >= 0 and ids.max() < 4 and np.allclose(w.sum(1), 1, atol=1e-5))
check("weights: each strand's nearest guide is its own tuft's", np.mean(ids[:, 0] == own) > 0.97,
      f"{np.mean(ids[:, 0] == own):.3f}")
check("weights: nearest first (weights fall)", np.all(np.diff(w, axis=1) <= 1e-6))

# --- export: the file holds the guides' groom_id and the weights
for it in s.items:
    it.include = it.obj in (hair, g)
abc = OUT / "groom_guides.abc"
s.export_ids = False
r = bpy.ops.mfb.groom_export(filepath=str(abc))
check("export with guide weights finishes", r == {"FINISHED"} and abc.exists())
a = Alembic(abc)
geoms = {}
for path, ref in a.objects():
    if path.count("/") == 2:
        geoms[path.split("/")[1]] = a.find(a.top_props(ref), ".geom")
hgeom = next(v for k, v in geoms.items() if "guides" not in k)
ggeom = next(v for k, v in geoms.items() if "guides" in k)


def arb(geom, name):
    return a.find(geom["ref"], ".arbGeomParams", name)


cg, gw = arb(hgeom, "groom_closest_guides"), arb(hgeom, "groom_guide_weights")
check("groom_closest_guides: float32[3], uniform (one per strand)",
      cg is not None and cg["pod"] == "float32" and cg["extent"] == 3 and "geoScope=uni" in cg["meta"]
      and len(a.values(cg)) == n, cg and (cg["pod"], cg["extent"], cg["meta"]))
check("groom_guide_weights: float32[3], uniform", gw is not None and gw["pod"] == "float32" and gw["extent"] == 3
      and "geoScope=uni" in gw["meta"])
hid, gid = arb(hgeom, "groom_id"), arb(ggeom, "groom_id")
check("groom_id written though Strand IDs is off (the weights refer to it)", hid is not None and gid is not None)
if cg is not None and gid is not None:
    file_ids = a.values(cg)
    guide_ids = a.values(gid)
    check("groom_closest_guides holds the groom_id of the right guides in the file",
          np.array_equal(file_ids.astype(int), guide_ids[ids]), (file_ids[:2].tolist(), guide_ids.tolist()))
    check("groom_guide_weights holds the stored weights", np.allclose(a.values(gw), w, atol=1e-6))
check("the guides carry no guide weights of their own", arb(ggeom, "groom_closest_guides") is None)
check("guides exported as guides in the hair's group", set(a.values(arb(ggeom, "groom_guide")).tolist()) == {1}
      and set(a.values(arb(ggeom, "groom_group_id")).tolist()) == {5})
s.export_ids = True

# --- refusals: nothing written
bad = OUT / "groom_guides_bad.abc"
gi.include = False
check("refused: the guides the weights name aren't in the export",
      refused(lambda: bpy.ops.mfb.groom_export(filepath=str(bad)), "hair_guides", "Clear Weights")
      and not bad.exists())
gi.include = True
hair2 = make_hair("hair_back", [st + np.array([0, 0.25, 0]) for st in strands[:20]], scalp)
bpy.ops.mfb.groom_refresh()
h2 = next(it for it in s.items if it.obj == hair2)
gi = next(it for it in s.items if it.obj == g)           # the refresh made the rows anew
h2.group_id, h2.include, gi.group_id = 6, True, 6       # group 6 has hair, so only the guide weights' rule refuses
check("refused: the guides are in another group",
      refused(lambda: bpy.ops.mfb.groom_export(filepath=str(bad)), "group 5") and not bad.exists())
gi.group_id, h2.group_id = 5, 5
check("refused: some hair in the file has guide weights and some has none",
      refused(lambda: bpy.ops.mfb.groom_export(filepath=str(bad)), "hair_back", "every strand") and not bad.exists())
h2.include = False
real = g.data
small = bpy.data.hair_curves.new("small")
small.add_curves([8, 8])
g.data = small
check("refused: the guides changed since the weights were written",
      refused(lambda: bpy.ops.mfb.groom_export(filepath=str(bad)), "Write Weights again") and not bad.exists())
g.data = real
bpy.data.hair_curves.remove(small)

# --- Write Weights with the guides picked as the active object
gg.clear_weights(hair)
select(hair, g, active=g)
r = bpy.ops.mfb.groom_write_guide_weights()
check("Write Guide Weights with the guides selected last", r == {"FINISHED"} and gg.has_weights(hair))

# --- Clear, then export without weights
select(hair)
bpy.ops.mfb.groom_clear_guide_weights()
check("Clear Guide Weights removes them", not gg.has_weights(hair))
check("Clear again: refused, nothing to clear", refused(bpy.ops.mfb.groom_clear_guide_weights, "None"))
h2.include = True
abc2 = OUT / "groom_guides_plain.abc"
r = bpy.ops.mfb.groom_export(filepath=str(abc2))
a2 = Alembic(abc2)
has_cg = any(a2.find(a2.find(a2.top_props(ref), ".geom")["ref"], ".arbGeomParams", "groom_closest_guides")
             for p, ref in a2.objects() if p.count("/") == 2)
check("without weights the file has no groom_closest_guides", r == {"FINISHED"} and not has_cg)

# --- remaking guides drops weights that named the old ones
gs.write_weights = True
select(hair)
bpy.ops.mfb.groom_make_guides()
gs.write_weights = False
bpy.ops.mfb.groom_make_guides()
check("Make Guides without Write Guide Weights clears the old weights", not gg.has_weights(hair))

# --- Per cm2 counts the scalp in real square centimetres: whatever unit the scene has, whatever Scale the file gets
gs.mode, gs.per_cm2, gs.points, gs.write_weights = "DENSITY", 1.0, 8, False
select(hair)
bpy.ops.mfb.groom_make_guides()
in_metres = len(gg.linked_guides(hair).data.curves)
check("Per cm2 in a metre scene: fewer guides than strands", 2 <= in_metres < len(strands) // 2,
      f"{in_metres} guides for {len(strands)} strands")
s.unit_scale = 1.0                                         # the file's Scale is not the scene's unit
bpy.ops.mfb.groom_make_guides()
check("Per cm2 doesn't depend on the Groom Exporter's Scale", len(gg.linked_guides(hair).data.curves) == in_metres,
      f"{len(gg.linked_guides(hair).data.curves)} guides at Scale 1, {in_metres} at Scale 100")
s.unit_scale = 100.0
cm_hair = make_hair("hair_cm", [st * 100.0 for st in strands], None, radius=0.004)   # the same hair, in centimetres
bpy.context.scene.unit_settings.scale_length = 0.01
select(cm_hair)
bpy.ops.mfb.groom_make_guides()
in_cm = len(gg.linked_guides(cm_hair).data.curves)
check("Per cm2 in a centimetre scene: as many guides as the same hair gets in a metre scene", in_cm == in_metres,
      f"{in_cm} guides in centimetres, {in_metres} in metres, {len(strands)} strands")
bpy.context.scene.unit_settings.scale_length = 1.0

print(f"\n{sum(results)}/{len(results)} checks passed")
mfb.unregister()
sys.exit(0 if all(results) else 1)

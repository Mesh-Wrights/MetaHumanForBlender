"""Headless test of Strand Look (Groom Exporter -> Strand Look) and of what the Groom Exporter writes from it.

"C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup \
    --python tests/blender_strand_look_test.py -- <out_dir>

Builds a scalp with hair and guide curves (no Epic data), then:
  1. refusals change nothing (no hair selected, no guides picked, no guide map, nothing ticked, Edit Mode);
  2. Apply Strand Look sets radius, color, roughness and clump_id as core/strand_look.py works them out, in the
     object's own scale, on every selected hair, and copies the look's settings to each;
  3. clumps from the nearest guide, from a count, and from Blender's Create Guide Index Map node;
  4. undo and redo;
  5. Export Groom writes groom_roughness (float32, vertex), groom_clumpid (int32, uniform), groom_color per vertex
     (also from a per-strand colour) and the widths, and leaves them out when their options are off;
  6. the panel sits inside the Groom Exporter, and presets keep the new export options.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _alembic_reader import Alembic  # noqa: E402
from _testutil import reset_scene  # noqa: E402

OUT = (Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else ROOT / "tests/out/strand_look").resolve()
OUT.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def make_scalp():
    n = 11
    verts, uvs_v = [], []
    for j in range(n):
        for i in range(n):
            u, v = i / (n - 1), j / (n - 1)
            x, y = -0.1 + 0.2 * u, -0.1 + 0.2 * v
            verts.append((x, y, 1.6 + 0.2 * math.cos(x * 4) * math.cos(y * 4)))
            uvs_v.append((u, v))
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    me = bpy.data.meshes.new("scalp")
    me.from_pydata(verts, [], faces)
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uv.data[li].uv = uvs_v[me.loops[li].vertex_index]
    ob = bpy.data.objects.new("scalp", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, verts


def make_hair(name, roots, points, surface, radius=0.00005, seg=0.01):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([points] * len(roots))
    pos = [(r[0] + 0.002 * k, r[1], r[2] + seg * k) for r in roots for k in range(points)]
    cd.position_data.foreach_set("vector", np.array(pos, np.float32).ravel())
    ra = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.full(len(pos), radius, np.float32))
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    cd.surface = surface
    cd.surface_uv_map = "UVMap"
    return ob


def attr(obj, name):
    a = obj.data.attributes.get(name)
    if a is None:
        return None
    if a.data_type == "FLOAT_COLOR":
        v = np.zeros(len(a.data) * 4, np.float32)
        a.data.foreach_get("color", v)
        return v.reshape(-1, 4)
    v = np.zeros(len(a.data), np.int64 if a.data_type == "INT" else np.float32)
    a.data.foreach_get("value", v)
    return v


def shape(obj):
    from mfb.groom import strand_look as GL
    return GL._shape(obj.data)


def select(*objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def run(op):
    try:
        return op()
    except RuntimeError as exc:                   # an operator's ERROR report is raised in background mode
        return str(exc)


reset_scene()
import mfb  # noqa: E402
mfb.register()
from mfb.core import strand_look as SL  # noqa: E402
from mfb.groom import strand_look as GL  # noqa: E402

scalp, sverts = make_scalp()
roots = [sverts[i] for i in range(0, 121, 3)]                  # 41 strands
hair = make_hair("hair_strands", roots, 8, scalp)
guide_roots = [sverts[i] for i in (12, 20, 100, 108, 60)]
guides = make_hair("hair_guides", guide_roots, 4, scalp)
radius0 = attr(hair, "radius").copy()

check("the Strand Look panel sits inside the Groom Exporter",
      getattr(bpy.types, "MFB_PT_groom_strand_look", None) is not None
      and bpy.types.MFB_PT_groom_strand_look.bl_parent_id == "MFB_PT_groom")
check("every object has its own Strand Look settings", hasattr(hair, "mfb_strand_look"))


class StubLayout:
    """Stands in for a UI layout in background mode: records what the panel draws, checks each property exists."""
    def __init__(self, log):
        self.log, self.active, self.scale_y = log, True, 1.0

    def _sub(self, *_a, **_k):
        return StubLayout(self.log)
    box = column = row = _sub

    def prop(self, data, name, **_k):
        self.log.append(("prop", name, hasattr(data, name)))

    def label(self, text="", **_k):
        self.log.append(("label", text, True))

    def operator(self, idname, **_k):
        mod, op = idname.split(".")
        self.log.append(("operator", idname, hasattr(getattr(bpy.ops, mod), op)))


def draw_panel(active):
    log = []
    bpy.context.view_layer.objects.active = active
    GL.MFB_PT_groom_strand_look.draw(type("P", (), {"layout": StubLayout(log)})(), bpy.context)
    return log


drawn = draw_panel(hair)
check("panel: draws the active hair's settings, every property and the operator exist",
      all(ok for _k, _n, ok in drawn) and ("operator", "mfb.strand_look_apply", True) in drawn
      and sum(1 for k, _n, _ok in drawn if k == "prop") >= 16, [n for _k, n, ok in drawn if not ok])
drawn = draw_panel(scalp)
check("panel: asks for a hair object when the active one isn't", drawn == [("label", "Select a hair Curves object", True)])
for src in ("GUIDES", "COUNT"):
    hair.mfb_strand_look.clump_source = src
    drawn = draw_panel(hair)
    check(f"panel: clumps from {src} show their own setting",
          ("prop", "clump_guides" if src == "GUIDES" else "clump_count", True) in drawn)
hair.mfb_strand_look.clump_source = "GUIDES"

look = hair.mfb_strand_look
look.root_width_mm, look.tip_width_mm, look.taper_start = 0.1, 0.02, 0.5
look.colour, look.tip_colour = (0.1, 0.05, 0.02), (0.3, 0.2, 0.1)
look.colour_variation, look.greys, look.grey_colour = 0.1, 0.2, (0.6, 0.6, 0.6)
look.roughness, look.tip_roughness, look.roughness_variation = 0.25, 0.5, 0.05
look.seed = 4

# --- 1. refusals change nothing
select()
r = run(bpy.ops.mfb.strand_look_apply)
check("nothing selected: refused", r != {"FINISHED"} and "Select the hair" in str(r), r)
select(hair)
look.use_clumps, look.clump_source, look.clump_guides = True, "GUIDES", None
r = run(bpy.ops.mfb.strand_look_apply)
check("clumps from guides with no guides picked: refused, nothing set",
      "Pick the guide curves" in str(r) and np.array_equal(attr(hair, "radius"), radius0)
      and attr(hair, "roughness") is None, r)
look.clump_guides = hair
r = run(bpy.ops.mfb.strand_look_apply)
check("hair as its own guides: refused", "its own clump guides" in str(r), r)
look.clump_source = "NODE"
r = run(bpy.ops.mfb.strand_look_apply)
check("clumps from the clump node without one: refused, says which node to add",
      "Create Guide Index Map" in str(r) and attr(hair, "roughness") is None, r)
look.use_width = look.use_colour = look.use_roughness = look.use_clumps = False
r = run(bpy.ops.mfb.strand_look_apply)
check("nothing ticked: refused", "Tick Width" in str(r), r)
look.use_width = look.use_colour = look.use_roughness = look.use_clumps = True
bpy.ops.object.mode_set(mode="EDIT")
check("not in Edit Mode (poll)", not bpy.ops.mfb.strand_look_apply.poll())
bpy.ops.object.mode_set(mode="OBJECT")

# --- 2. apply: width, colour, roughness, clumps from the nearest guide
look.clump_source, look.clump_guides = "GUIDES", guides
bpy.ops.ed.undo_push(message="Before Strand Look")
r = bpy.ops.mfb.strand_look_apply()
check("Apply Strand Look finishes", r == {"FINISHED"})
sizes, pos = shape(hair)
t = SL.strand_parameter(sizes, pos)
want_w = SL.taper_width(t, 0.1, 0.02, 0.5)
rad = attr(hair, "radius")
check("radius: half the tapered width, in metres", np.allclose(rad, want_w / 2000.0, atol=1e-9)
      and np.isclose(rad[0], 0.00005) and np.isclose(rad[7], 0.00001), (float(rad[0]), float(rad[7])))
col = attr(hair, "color")
want_c = SL.strand_colours(sizes, t, SL.ColourLook((0.1, 0.05, 0.02), (0.3, 0.2, 0.1), 0.1, 0.2, (0.6, 0.6, 0.6), 4))
check("color: a float colour per point, as the core works it out", col is not None
      and hair.data.attributes["color"].domain == "POINT" and np.allclose(col[:, :3], want_c, atol=1e-5)
      and np.allclose(col[:, 3], 1.0))
greys = np.isclose(col[SL.starts(sizes), 0], col[SL.starts(sizes), 1], atol=1e-4)
check("color: some strands are grey, most aren't", 0 < greys.sum() < len(sizes) * 0.5, int(greys.sum()))
rough = attr(hair, "roughness")
check("roughness: a float per point, root to tip, per-strand variation",
      rough is not None and np.allclose(rough, SL.strand_roughness(sizes, t, SL.RoughnessLook(0.25, 0.5, 0.05, 4)),
                                        atol=1e-6) and np.ptp(rough[SL.starts(sizes)]) > 0.01)
clump = attr(hair, "clump_id")
mw = np.array(hair.matrix_world)
want_k = SL.clumps_from_guides(pos[SL.starts(sizes)], np.array(guide_roots))
check("clump_id: an int per strand, the nearest guide's index", clump is not None
      and hair.data.attributes["clump_id"].domain == "CURVE" and np.array_equal(clump, want_k)
      and set(clump.tolist()) <= set(range(5)), sorted(set(clump.tolist())))

# --- 4. undo and redo
if bpy.app.background:
    bpy.ops.ed.undo_push(message="Apply Strand Look")
    bpy.ops.ed.undo()
    hair = bpy.data.objects["hair_strands"]
    check("undo: the hair's own radius back, no roughness or clumps",
          np.array_equal(attr(hair, "radius"), radius0) and attr(hair, "roughness") is None
          and attr(hair, "clump_id") is None)
    bpy.ops.ed.redo()
    hair = bpy.data.objects["hair_strands"]
    check("redo: the look back", np.allclose(attr(hair, "radius"), want_w / 2000.0, atol=1e-9)
          and attr(hair, "clump_id") is not None)
    guides = bpy.data.objects["hair_guides"]
    scalp = bpy.data.objects["scalp"]
    look = hair.mfb_strand_look

# object scale: the width is in the world, so the radius in the object's own units is smaller
hair.scale = (2.0, 2.0, 2.0)
bpy.context.view_layer.update()
select(hair)
look.use_clumps = False
bpy.ops.mfb.strand_look_apply()
check("scaled hair: radius in its own units, so the width in the world is as set",
      np.isclose(attr(hair, "radius")[0] * 2.0, 0.00005), float(attr(hair, "radius")[0]))
hair.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()

# several hair objects: the active one's look goes on all of them
hair2 = make_hair("hair_more", roots[:10], 5, scalp)
hair2.mfb_strand_look.root_width_mm = 0.3
select(hair, hair2, active=hair)
look.use_clumps, look.clump_source, look.clump_count = True, "COUNT", 6
r = bpy.ops.mfb.strand_look_apply()
s2, p2 = shape(hair2)
check("several selected: each gets the active hair's look and keeps its settings",
      r == {"FINISHED"} and hair2.mfb_strand_look.root_width_mm == look.root_width_mm
      and hair2.mfb_strand_look.clump_count == 6
      and np.allclose(attr(hair2, "radius"), SL.taper_width(SL.strand_parameter(s2, p2), 0.1, 0.02, 0.5) / 2000.0))

# --- 3. clumps from a count
k = attr(hair, "clump_id")
check("clumps from a count: that many clumps", len(np.unique(k)) == 6, len(np.unique(k)))
check("clumps from a count: as the core works them out",
      np.array_equal(k, SL.clumps_by_count(pos[SL.starts(sizes)], 6, look.seed)))

# --- 3. clumps from Blender's Create Guide Index Map node (an Essentials asset of Blender's)
asset = next((p for p in (Path(bpy.utils.system_resource("DATAFILES")) / "assets" / sub / "procedural_hair_node_assets.blend"
                          for sub in ("nodes", "geometry_nodes")) if p.exists()), None)
if asset is None:
    print("[SKIP] Blender's procedural hair node assets not found: clump node not tested")
else:
    with bpy.data.libraries.load(str(asset)) as (src, dst):
        dst.node_groups = ["Create Guide Index Map"]
    ng = bpy.data.node_groups["Create Guide Index Map"]
    for item in ng.interface.items_tree:          # set before the modifier takes the group: it copies the defaults
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == "Guide Distance":
            item.default_value = 0.04
    mod = hair.modifiers.new("Guide Map", "NODES")
    mod.node_group = ng
    bpy.context.view_layer.update()
    ev = hair.evaluated_get(bpy.context.evaluated_depsgraph_get())
    ga = ev.data.attributes.get(GL.GUIDE_INDEX)
    check("Blender's Create Guide Index Map stores guide_curve_index", ga is not None, None if ga is None else ga.domain)
    if ga is not None:
        gv = np.zeros(len(ga.data), np.int64)
        ga.data.foreach_get("value", gv)
        if ga.domain == "POINT":
            gv = gv[SL.starts(sizes)]
        select(hair)
        look.clump_source = "NODE"
        r = bpy.ops.mfb.strand_look_apply()
        k = attr(hair, "clump_id")
        check("clumps from the clump node: its guide index per strand", r == {"FINISHED"}
              and np.array_equal(k, SL.compact_ids(gv)) and 1 < len(np.unique(k)) < len(sizes),
              f"{len(np.unique(k))} clumps")
    hair.modifiers.remove(mod)

# --- 5. export
look.clump_source = "GUIDES"
select(hair)
bpy.ops.mfb.strand_look_apply()
gs = bpy.context.scene.mfb_groom
bpy.ops.mfb.groom_refresh()
for it in gs.items:
    it.include = it.obj in (hair, guides)
    it.group_id = 0
abc = OUT / "strand_look.abc"
r = bpy.ops.mfb.groom_export(filepath=str(abc))
check("Export Groom finishes", r == {"FINISHED"} and abc.exists())


def geoms(path):
    a = Alembic(path)
    out = {}
    for p, ref in a.objects():
        if p.count("/") == 2:
            out[p.split("/")[1]] = a.find(a.top_props(ref), ".geom")
    return a, out


a, g = geoms(abc)
hg = next(v for k_, v in g.items() if "guides" not in k_)
gg = next(v for k_, v in g.items() if "guides" in k_)


def arb(geom, name):
    return a.find(geom["ref"], ".arbGeomParams", name)


ro = arb(hg, "groom_roughness")
check("groom_roughness: float32, vertex scope, the hair's roughness",
      ro and ro["pod"] == "float32" and ro["extent"] == 1 and "geoScope=vtx" in ro["meta"]
      and np.allclose(a.values(ro), attr(hair, "roughness"), atol=1e-6), None if not ro else (ro["pod"], ro["meta"]))
cl = arb(hg, "groom_clumpid")
check("groom_clumpid: int32, uniform scope, the hair's clump IDs",
      cl and cl["pod"] == "int32" and cl["extent"] == 1 and "geoScope=uni" in cl["meta"]
      and np.array_equal(a.values(cl), attr(hair, "clump_id")), None if not cl else (cl["pod"], cl["meta"]))
co = arb(hg, "groom_color")
check("groom_color: per vertex, the hair's colour",
      co and "geoScope=vtx" in co["meta"] and np.allclose(a.values(co), attr(hair, "color")[:, :3], atol=1e-5))
w = a.find(hg["ref"], "width") or a.find(hg["ref"], ".widths")
check("widths: the tapered width in cm (root 0.01, tip 0.002)",
      w is not None and np.allclose(a.values(w), want_w / 10.0, atol=1e-6), None if w is None else
      (float(a.values(w)[0]), float(a.values(w)[7])))
check("guides without a look: no roughness or clumps", arb(gg, "groom_roughness") is None
      and arb(gg, "groom_clumpid") is None)

# a per-strand colour is written per vertex: Unreal's groom builder reads colour per vertex only
cd = guides.data
ca = cd.attributes.new("color", "FLOAT_COLOR", "CURVE")
ca.data.foreach_set("color", np.tile(np.array([0.2, 0.4, 0.6, 1.0], np.float32), len(cd.curves)))
abc2 = OUT / "strand_look_curve_colour.abc"
bpy.ops.mfb.groom_export(filepath=str(abc2))
a, g = geoms(abc2)
gg = next(v for k_, v in g.items() if "guides" in k_)
co = arb(gg, "groom_color")
check("a per-strand colour is written per vertex", co and "geoScope=vtx" in co["meta"]
      and len(a.values(co)) == len(cd.points) and np.allclose(a.values(co), (0.2, 0.4, 0.6), atol=1e-5),
      None if not co else co["meta"])

gs.export_roughness = gs.export_clumps = False
abc3 = OUT / "strand_look_off.abc"
bpy.ops.mfb.groom_export(filepath=str(abc3))
a, g = geoms(abc3)
hg = next(v for k_, v in g.items() if "guides" not in k_)
check("Roughness and Clump IDs off: not written", arb(hg, "groom_roughness") is None
      and arb(hg, "groom_clumpid") is None and arb(hg, "groom_color") is not None)

# --- 6. presets keep the new options
preset = OUT / "strand_look_preset.json"
bpy.ops.mfb.groom_preset_save(filepath=str(preset))
gs.export_roughness = gs.export_clumps = True
bpy.ops.mfb.groom_preset_load(filepath=str(preset))
check("presets keep Roughness and Clump IDs", not gs.export_roughness and not gs.export_clumps)

# --- 7. a scene in centimetres
bpy.context.scene.unit_settings.scale_length = 0.01
look = hair.mfb_strand_look
look.use_width, look.root_width_mm = True, 0.08
select(hair)
bpy.ops.mfb.strand_look_apply()
check("in centimetres, 0.08 mm is a radius of 0.004 units", abs(attr(hair, "radius").max() - 0.004) < 1e-6,
      attr(hair, "radius").max())
bpy.context.scene.unit_settings.scale_length = 1.0

# --- 8. several selected, the active hair made last: the panel shows its settings, so its look goes on all of them
first = make_hair("a_made_first", roots[:6], 5, scalp)
last = make_hair("b_made_last", roots[6:12], 5, scalp)
mine = last.mfb_strand_look
mine.use_width = mine.use_roughness = mine.use_clumps = False
mine.colour = mine.tip_colour = (1.0, 0.0, 0.0)
mine.colour_variation = 0.0
widths = attr(first, "radius").copy(), attr(last, "radius").copy()
select(first, last, active=last)
r = run(bpy.ops.mfb.strand_look_apply)
red = [attr(o, "color") for o in (first, last)]
check("several selected: the active hair's look, also when it isn't the first of them in the scene",
      r == {"FINISHED"} and all(c is not None and np.allclose(c[:, :3], (1.0, 0.0, 0.0), atol=1e-4) for c in red)
      and np.array_equal(attr(first, "radius"), widths[0]) and np.array_equal(attr(last, "radius"), widths[1]),
      (r, None if red[1] is None else red[1][0].round(3).tolist(), float(attr(last, "radius")[0])))
check("... and the other hair gets the active hair's settings, which stay as they were set",
      tuple(mine.colour) == (1.0, 0.0, 0.0) and not mine.use_width
      and tuple(first.mfb_strand_look.colour) == (1.0, 0.0, 0.0) and not first.mfb_strand_look.use_width,
      (tuple(mine.colour), mine.use_width, tuple(first.mfb_strand_look.colour), first.mfb_strand_look.use_width))
select(first, active=last)                     # the active hair not selected: it is set too, with its own look
first.mfb_strand_look.colour = first.mfb_strand_look.tip_colour = (0.0, 0.0, 1.0)
last.select_set(False)
r = run(bpy.ops.mfb.strand_look_apply)
check("the active hair counts when it isn't selected, and its look is the one set",
      r == {"FINISHED"} and all(np.allclose(attr(o, "color")[:, :3], (1.0, 0.0, 0.0), atol=1e-4)
                                for o in (first, last)), r)

print(f"\n{sum(results)}/{len(results)} checks passed")
mfb.unregister()
sys.exit(0 if all(results) else 1)

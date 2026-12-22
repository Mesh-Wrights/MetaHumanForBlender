"""Headless test of Hat Hair (groom/hat_hair.py).

blender -b --factory-startup --python tests/blender_hat_hair_test.py [-- <out folder>]

Needs no Epic data: a round head (10 cm) with UVs, a cap over it (15 mm out, open below 70 degrees from the top, made
thick by a Solidify modifier), and hair Curves growing from the head: short strands on the crown, long ones over the
side and down past the brim, and some under the chin. Checks: the copy and its name, the original left alone and
hidden, every point under the cap at least the gap under it and above the scalp, the hidden strands removed (or
kept), the attributes kept, hair made by modifiers baked into the copy, the Groom Exporter list, exporting the copy,
every refusal changes nothing, a head wound inward, undo, and Adjust Last Operation.
"""
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender.ctx import window_override  # noqa: E402
from mfb.core import hat_hair as H  # noqa: E402
from mfb.groom import export as gexport  # noqa: E402
from mfb.groom import guides as GG  # noqa: E402
from mfb.groom import hat_hair as HH  # noqa: E402
from mfb.groom import ui as gui  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
temp = tempfile.TemporaryDirectory(prefix="hat_hair_", ignore_cleanup_errors=True)
OUT = Path(args[0]) if args else Path(temp.name)
OUT.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


R, RH, BRIM_DEG, GAP = 0.1, 0.115, 70.0, 1.0
ZB = RH * np.cos(np.radians(BRIM_DEG))


def uv_sphere(r, rings=32, segs=64):
    verts = [(0.0, 0.0, r)]
    for i in range(1, rings):
        th = np.pi * i / rings
        for j in range(segs):
            ph = 2 * np.pi * j / segs
            verts.append((r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)))
    verts.append((0.0, 0.0, -r))
    faces = [(0, 1 + j, 1 + (j + 1) % segs) for j in range(segs)]
    for i in range(rings - 2):
        a, b = 1 + i * segs, 1 + (i + 1) * segs
        faces += [(a + j, b + j, b + (j + 1) % segs, a + (j + 1) % segs) for j in range(segs)]
    last, base = len(verts) - 1, 1 + (rings - 2) * segs
    faces += [(base + j, last, base + (j + 1) % segs) for j in range(segs)]
    return np.array(verts), faces


def new_mesh(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_head(name="Head", flipped=False):
    v, f = uv_sphere(R)
    head = new_mesh(name, v, [tuple(reversed(x)) for x in f] if flipped else f)
    uv = head.data.uv_layers.new(name="UVMap")
    for loop in head.data.loops:
        p = v[loop.vertex_index]
        uv.data[loop.index].uv = (0.5 + np.arctan2(p[1], p[0]) / (2 * np.pi), 0.5 + p[2] / (2 * R))
    return head


def make_cap():
    v, f = uv_sphere(RH)
    keep = [x for x in f if v[list(x)].mean(0)[2] > ZB]
    used = sorted({i for x in keep for i in x})
    remap = {o: n for n, o in enumerate(used)}
    cap = new_mesh("Cap", v[used], [tuple(remap[i] for i in x) for x in keep])
    sol = cap.modifiers.new("Thick", "SOLIDIFY")          # 3 mm thick, outward: the inner side stays at RH
    sol.thickness, sol.offset = 0.003, 1.0
    return cap


def on_sphere(theta_deg, phi_deg, r=R):
    th, ph = np.radians(theta_deg), np.radians(phi_deg)
    return r * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def strands():
    out, kinds = [], []
    for th in (5, 20, 35, 50):
        for phi in range(0, 360, 30):
            d = on_sphere(th, phi) / R
            out.append([on_sphere(th, phi) + d * t for t in np.linspace(0, 0.03, 12)])
            kinds.append("crown")
    for phi in range(0, 360, 20):
        root = on_sphere(55, phi)
        top = root + root / R * 0.03
        pts = [root + root / R * t for t in np.linspace(0, 0.03, 6)[:-1]]
        pts += [top + np.array([0, 0, -z]) for z in np.linspace(0, 0.15, 25)]
        out.append(pts)
        kinds.append("long")
    for phi in range(0, 360, 45):
        root = on_sphere(150, phi)
        out.append([root + root / R * t for t in np.linspace(0, 0.02, 8)])
        kinds.append("chin")
    return out, np.array(kinds)


def make_hair(name, surface, offset=(0.0, 0.0, 0.0)):
    ss, kinds = strands()
    sizes = [len(s) for s in ss]
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves(sizes)
    world = np.concatenate([np.array(s) for s in ss])
    cd.position_data.foreach_set("vector", (world - np.array(offset)).astype(np.float32).ravel())
    r = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.linspace(0.0001, 0.00002, len(world)).astype(np.float32))
    col = cd.attributes.new("color", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.tile([0.3, 0.2, 0.1, 1.0], len(world)).astype(np.float32))
    uv = cd.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    uv.data.foreach_set("vector", np.stack([np.arange(len(ss)) / len(ss), np.full(len(ss), 0.5)], 1)
                        .astype(np.float32).ravel())
    tag = cd.attributes.new("tag", "INT", "CURVE")
    tag.data.foreach_set("value", np.arange(len(ss), dtype=np.int32))
    if surface is not None:
        cd.surface, cd.surface_uv_map = surface, "UVMap"
    obj = bpy.data.objects.new(name, cd)
    obj.location = offset
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj, np.array(sizes), world, kinds


def positions(obj):
    """(sizes, world points) of a Curves object's own data (not evaluated)."""
    c = obj.data
    off = np.zeros(len(c.curves) + 1, np.int64)
    c.curve_offset_data.foreach_get("value", off)
    co = np.zeros(len(c.points) * 3, np.float32)
    c.position_data.foreach_get("vector", co)
    mw = np.array(obj.matrix_world)
    return np.diff(off), co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]


def attr(obj, name, width=1, key="value", dtype=np.float32):
    a = obj.data.attributes[name]
    buf = np.zeros(len(a.data) * width, dtype)
    a.data.foreach_get(key, buf)
    return buf.reshape(len(a.data), -1) if width > 1 else buf


def select(*objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[-1] if objs else None)


def hat_hair(*objs, active=None, **kw):
    """Run the operator on a selection, with an undo step as a click makes: (result, error message)."""
    select(*objs, active=active)
    try:
        return bpy.ops.mfb.groom_hat_hair("EXEC_DEFAULT", True, **kw), ""
    except RuntimeError as e:
        return {"CANCELLED"}, str(e).strip().splitlines()[-1]


def state():
    return sorted(o.name for o in bpy.data.objects), sorted(c.name for c in bpy.data.hair_curves)


def strand_lengths(sizes, world):
    return H.lengths(world, sizes)


# ---------------------------------------------------------------- set up

reset_scene()
mfb.register()
scene = bpy.context.scene
check("Hat Hair: its operator, its panel under the Groom Exporter, its settings",
      hasattr(bpy.types, "MFB_PT_groom_hat_hair") and bpy.types.MFB_PT_groom_hat_hair.bl_parent_id == "MFB_PT_groom"
      and hasattr(bpy.ops.mfb, "groom_hat_hair") and scene.mfb_hat_hair.gap_mm == H.GAP_MM)
head = make_head()
cap = make_cap()
cap_co = np.array([v.co[:] for v in cap.data.vertices])
BRIM = np.degrees(np.arccos(cap_co[:, 2] / np.linalg.norm(cap_co, axis=1))).max()   # 67.5: the cap's last ring


def under_cap(w):
    """The points well under the cap: more than a degree in from its brim, seen from the head's middle."""
    return np.degrees(np.arccos(w[:, 2] / np.linalg.norm(w, axis=1))) < BRIM - 1.0


hair, sizes, world0, kinds = make_hair("Hair", head, offset=(0.0, 0.0, 0.01))
sid = H.strand_of(sizes)
check("the hair reads back where it was made (an object moved 1 cm, its points 1 cm less)",
      np.allclose(positions(hair)[1], world0, atol=1e-6))
bpy.ops.mfb.groom_refresh()

# ---------------------------------------------------------------- refusals change nothing

before = state()
co_before = positions(hair)[1].copy()
for label, objs, active, want in (
        ("nothing selected", (), None, "Select the hair"),
        ("only the hair", (hair,), None, "Select the hat too"),
        ("the hair and its own head", (hair, head), None, "is the mesh the hair grows from"),
        ("two hats, neither active", (hair, cap, make_head("Other")), hair, "Select one hat")):
    ran, err = hat_hair(*objs, active=active)
    check(f"refused, {label}: '{want}...', nothing changed", ran == {"CANCELLED"} and want in err
          and np.array_equal(positions(hair)[1], co_before), err)
bpy.data.objects.remove(bpy.data.objects["Other"])
before = state()
bare, *_ = make_hair("Bare", None)
ran, err = hat_hair(bare, cap)
check("refused, hair with no surface and no head selected: set its Surface or select the head", ran == {"CANCELLED"}
      and "no surface mesh" in err, err)
bpy.data.hair_curves.remove(bare.data)
cap.location.z += 1.0
bpy.context.view_layer.update()
ran, err = hat_hair(hair, cap)
check("refused, the cap a metre above the head: nothing to press, nothing made", ran == {"CANCELLED"}
      and "Nothing to press" in err and state() == before and not hair.hide_get(), err)
cap.location.z -= 1.0
bpy.context.view_layer.update()

# ---------------------------------------------------------------- the copy

bpy.ops.ed.undo_push(message="before Hat Hair")
ran, err = hat_hair(hair, cap, gap_mm=GAP)
copy = bpy.data.objects.get("Hair_hat")
check("Hat Hair runs and makes Hair_hat", ran == {"FINISHED"} and copy is not None and copy.type == "CURVES", err)
check("the original keeps its strands, and is hidden; the copy is selected and active",
      np.array_equal(positions(hair)[1], co_before) and hair.hide_get() and copy.select_get()
      and bpy.context.view_layer.objects.active == copy)
crown = kinds == "crown"
s1, w1 = positions(copy)
kept = np.flatnonzero(~crown)
check("the strands wholly under the cap (the 48 on the crown) are removed, the others kept in order",
      len(s1) == len(sizes) - crown.sum() and np.array_equal(s1, sizes[kept])
      and np.array_equal(attr(copy, "tag", dtype=np.int32), kept), f"{len(s1)} strands")
r1 = np.linalg.norm(w1, axis=1)
up = under_cap(w1)
check("every point under the cap is at least the gap inside it (the cap's inner side is 115 mm out)",
      (r1[up] <= RH - GAP / 1000 + 2e-4).all(), f"farthest {1000 * r1[up].max():.3f} mm")
check("every point is outside the head", (r1 >= R * np.cos(np.pi / 64) - 1e-6).all(),
      f"nearest {1000 * r1.min():.3f} mm from the middle")
roots1 = H.starts(s1)
roots0 = H.starts(sizes)[kept]
check("roots stay where they were", np.allclose(w1[roots1], world0[roots0], atol=1e-6))
long_ = kinds[kept] == "long"
l0 = strand_lengths(sizes, world0)[kept]
l1 = strand_lengths(s1, w1)
check("long strands keep their length, the chin strands are untouched",
      np.allclose(l1[long_], l0[long_], rtol=0.01) and np.allclose(
          w1[np.repeat(kinds[kept] == "chin", s1)], world0[np.repeat(kinds == "chin", sizes)], atol=1e-6),
      f"{100 * (1 - l1[long_] / l0[long_]).max():.2f}% shorter at most")
check("radius, colour, root UVs and other attributes come along for the strands kept",
      np.allclose(attr(copy, "radius"), attr(hair, "radius")[np.repeat(~crown, sizes)])
      and np.allclose(attr(copy, "surface_uv_coordinate", 2, "vector"),
                      attr(hair, "surface_uv_coordinate", 2, "vector")[kept])
      and np.allclose(attr(copy, "color", 4, "color"), attr(hair, "color", 4, "color")[np.repeat(~crown, sizes)])
      and copy.data.surface == head and copy.data.surface_uv_map == "UVMap")
items = {it.obj.name: it for it in scene.mfb_groom.items if it.obj}
check("the Groom Exporter lists the copy, not ticked, with the original's group", "Hair_hat" in items
      and not items["Hair_hat"].include and items["Hair_hat"].group_id == items["Hair"].group_id
      and items["Hair_hat"].group_name == items["Hair"].group_name)
rep = gexport.export_grooms(bpy.context, [gexport.GroomEntry(copy, 0, "hat")], str(OUT / "hat.abc"),
                            gexport.ExportOptions())
check("the copy exports as a groom of its own", rep.strands == len(s1) and (OUT / "hat.abc").stat().st_size > 0,
      f"{rep.strands} strands")

# ---------------------------------------------------------------- undo, and Adjust Last Operation

with bpy.context.temp_override(**window_override()):
    bpy.ops.ed.undo()
hair = bpy.data.objects["Hair"]
cap, head = bpy.data.objects["Cap"], bpy.data.objects["Head"]
check("one undo: no copy, the original shown again", "Hair_hat" not in bpy.data.objects and not hair.hide_get()
      and np.allclose(positions(hair)[1], co_before))

select(hair, cap)
bpy.ops.ed.undo_push(message="Select")                     # as a click does: the redo starts from there
ran, err = hat_hair(hair, cap, gap_mm=GAP)
op = bpy.context.window_manager.operators[-1]
check("the operator is kept for Adjust Last Operation, with its options", op.bl_idname == "MFB_OT_groom_hat_hair"
      and abs(op.properties.gap_mm - GAP) < 1e-6)
op.properties.gap_mm = 5.0
with bpy.context.temp_override(**window_override()):
    ran = bpy.ops.ed.undo_redo()
copy = bpy.data.objects.get("Hair_hat")
hair = bpy.data.objects["Hair"]
cap, head = bpy.data.objects["Cap"], bpy.data.objects["Head"]
s2, w2 = positions(copy)
r2 = np.linalg.norm(w2, axis=1)
up2 = under_cap(w2)
check("Gap 5 mm there: run again from before, one copy, everything 5 mm inside the cap", ran == {"FINISHED"}
      and "Hair_hat.001" not in bpy.data.objects and (r2[up2] <= RH - 0.005 + 2e-4).all(),
      f"farthest {1000 * r2[up2].max():.3f} mm")
bpy.data.objects.remove(copy)
hair.hide_set(False)

# ---------------------------------------------------------------- options, baked hair, a head wound inward

ran, err = hat_hair(hair, cap, remove_hidden=False, shorten=100.0)
copy = bpy.data.objects["Hair_hat"]
s3, w3 = positions(copy)
tips0 = world0[H.starts(sizes) + sizes - 1]
tips3 = w3[H.starts(s3) + s3 - 1]
check("Remove Hidden off keeps every strand; Shorten 100% leaves the long strands' tips where they were",
      ran == {"FINISHED"} and len(s3) == len(sizes) and np.allclose(tips3[kinds == "long"], tips0[kinds == "long"],
                                                                     atol=1e-5), err)
r3 = np.linalg.norm(w3, axis=1)
up3 = under_cap(w3)
check("... and the crown strands kept are under the cap", (r3[up3] <= RH - GAP / 1000 + 2e-4).all())
bpy.data.objects.remove(copy)
hair.hide_set(False)

guides, gsizes, gworld, _ = make_hair("Guides", head)
tree = bpy.data.node_groups.new("Pass", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gin, gout = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
tf = tree.nodes.new("GeometryNodeTransform")
tf.inputs["Translation"].default_value = (0.0, 0.0, 0.002)    # the modifier lifts the hair 2 mm
tree.links.new(gin.outputs[0], tf.inputs["Geometry"])
tree.links.new(tf.outputs["Geometry"], gout.inputs[0])
mod = guides.modifiers.new("Lift", "NODES")
mod.node_group = tree
bpy.context.view_layer.update()
ran, err = hat_hair(hair, guides, cap, active=cap, remove_hidden=True, shorten=0.0)
gcopy = bpy.data.objects.get("Guides_hat")
check("two hair objects at once: a copy of each", ran == {"FINISHED"} and gcopy is not None
      and "Hair_hat" in bpy.data.objects, err)
gs, gw = positions(gcopy)
chin = np.repeat(kinds[~crown] == "chin", gs)
check("hair shaped by a modifier: the copy holds the hair as shown (lifted 2 mm), without the modifier",
      len(gcopy.modifiers) == 0 and len(guides.modifiers) == 1
      and np.allclose(gw[chin], gworld[np.repeat(kinds == "chin", gsizes)] + (0, 0, 0.002), atol=1e-6))
check("... with its attributes", np.allclose(attr(gcopy, "radius"), attr(guides, "radius")[np.repeat(~crown, gsizes)])
      and np.array_equal(attr(gcopy, "tag", dtype=np.int32), np.flatnonzero(~crown))
      and gcopy.data.surface == head)
for o in (gcopy, bpy.data.objects["Hair_hat"], guides):
    bpy.data.objects.remove(o)
hair.hide_set(False)

inward = make_head("Inward", flipped=True)
ran, err = hat_hair(hair, inward, cap, active=cap, remove_hidden=True, shorten=0.0)
copy = bpy.data.objects.get("Hair_hat")
s5, w5 = positions(copy) if copy else (np.zeros(0), np.zeros((0, 3)))
r5 = np.linalg.norm(w5, axis=1)
up5 = under_cap(w5)
check("a head selected with the hair, its faces wound inward: used as the scalp, the same result",
      ran == {"FINISHED"} and len(s5) == len(sizes) - crown.sum() and (r5[up5] <= RH - GAP / 1000 + 2e-4).all(), err)

# ---------------------------------------------------------------- guide weights

bpy.data.objects.remove(copy)
hair.hide_set(False)
scene = bpy.context.scene           # the undo above made it another one
gs = scene.mfb_groom_guides
gs.mode, gs.total, gs.write_weights = "TOTAL", 20, True
select(hair)
bpy.ops.mfb.groom_make_guides()
guides = GG.linked_guides(hair)
check("the hair has guides and guide weights", guides is not None and GG.has_weights(hair))
ran, err = hat_hair(hair, guides, cap, active=cap, remove_hidden=True, shorten=0.0)
copy, gcopy = bpy.data.objects.get("Hair_hat"), bpy.data.objects.get(guides.name + "_hat")
check("hair and its guides: the hair's copy points to the guides' copy, and that one back, on it",
      ran == {"FINISHED"} and copy is not None and gcopy is not None and GG.linked_guides(copy) == gcopy
      and gcopy[GG.GUIDES_FOR] == copy and gcopy.parent == copy and GG.linked_guides(hair) == guides
      and guides[GG.GUIDES_FOR] == hair, err)
for it in scene.mfb_groom.items:
    it.include = it.obj in (copy, gcopy)
try:
    rep = gexport.export_grooms(bpy.context, gui.entries_from_settings(scene.mfb_groom), str(OUT / "hat_guides.abc"),
                                gui.options_from_settings(scene.mfb_groom))
    check("... and the two copies export", rep.strands == len(copy.data.curves) + len(gcopy.data.curves))
except ValueError as e:
    check("... and the two copies export", False, e)
for o in (gcopy, copy):
    bpy.data.objects.remove(o)
for o in (hair, guides):
    o.hide_set(False)
select(hair, cap)
done, notes = HH.run(bpy.context, [hair], cap, None, H.Options(gap_mm=GAP), True)
copy = done[0][1]
check("the hair alone: its copy has no weights or guides, and the message says why; the hair keeps its own",
      not GG.has_weights(copy) and GG.linked_guides(copy) is None and any("guide weights" in n for n in notes)
      and GG.has_weights(hair) and GG.linked_guides(hair) == guides, notes)
GG.clear_weights(hair)

# ---------------------------------------------------------------- the message

bpy.data.objects.remove(copy)
hair.hide_set(False)
select(hair, cap)
done, notes = HH.run(bpy.context, [hair], cap, None, H.Options(gap_mm=GAP), True)
msg = HH.message(done, cap)
print("  ", msg)
check("the message: the copy, how many strands pressed and removed, the original hidden, how to export",
      msg.startswith(f"Made Hair_hat: {len(sizes) - 8} of {len(sizes)} strands pressed under Cap, 48 hidden ones "
                     "removed") and "Hair hidden" in msg and "tick only it" in msg and not notes, msg)

temp.cleanup()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

"""Headless test of Hidden Skin (blender/hidden_skin.py): Find Covered Skin, and the mask Export to Unreal writes.

blender -b --factory-startup --python tests/blender_hidden_skin_test.py [-- <ArchetypeDNA folder> <out folder>]

Without arguments, on a rig and a body made here (an arm along X, with a groove, and two bare rods), so it needs no
Epic data. Checks: which skin a sleeve covers, worked out by hand; garments under the skin, too far, with a Mirror
modifier or a shape key; a bare limb beside a garment; the mark's margin, its vertex group and who owns it; every
refusal leaves the body alone; the mask's texels at the body's UVs, read back by Blender, and the exports that write
none. With the arguments, a T-shirt on Epic's archetype: the skin inside it is marked, the mask holds the same values at
the UVs of LODs 1 to 3, and the triangles that rule would remove, worked out again here, are all covered.
"""
import math
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, hidden_skin as HS  # noqa: E402
from mfb.blender.export_ue import export_meshes  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
temp = tempfile.TemporaryDirectory(prefix="hidden_skin_", ignore_cleanup_errors=True)
OUT = Path(temp.name)


def check(label, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# ---------------------------------------------------------------- helpers

def new_mesh(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tube(xs, radii, y=0.0, sides=24, around=1.0):
    """Vertices and faces of an open tube along X, centred on (y, Z); `around` < 1: only that much of its turn, from
    the side that faces +Y."""
    n = sides if around == 1.0 else int(sides * around) + 1
    verts = [(x, y + r * math.cos(2 * math.pi * s / sides), Z + r * math.sin(2 * math.pi * s / sides))
             for x, r in zip(xs, np.broadcast_to(radii, len(xs))) for s in range(n)]
    faces = [(r * n + s, r * n + (s + 1) % n, (r + 1) * n + (s + 1) % n, (r + 1) * n + s)
             for r in range(len(xs) - 1) for s in range(n if around == 1.0 else n - 1)]
    return verts, faces


def paint(obj, groups):
    """Replace the weights of the named groups: {group: one weight per vertex, or one for all}."""
    for name, weights in groups.items():
        old = obj.vertex_groups.get(name)
        if old is not None:
            obj.vertex_groups.remove(old)
        vg = obj.vertex_groups.new(name=name)
        for i, w in enumerate(np.broadcast_to(weights, len(obj.data.vertices)).tolist()):
            if w > 0:
                vg.add([i], w, "REPLACE")


report = [""]


def run(op, objs, **kw):
    """Run an operator with `objs` selected, the last one active; its report is in `report`."""
    out = StringIO()
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[-1] if objs else None,
                                   object=objs[-1] if objs else None):
        try:
            with redirect_stdout(out):
                result = op(**kw)
        except RuntimeError as e:
            report[0] = str(e).strip()
            return {"CANCELLED"}
    report[0] = out.getvalue().strip()
    return result


def worn(name, verts, faces):
    """A garment bound to the character."""
    obj = new_mesh(name, verts, faces)
    assert run(bpy.ops.mfb.bind_to_body, [obj], armature=arm.name) == {"FINISHED"}, report[0]
    return obj


def find(*garments, margin=0.0, replace=True, **kw):
    return run(bpy.ops.mfb.find_covered_skin, garments, armature=arm.name, margin=margin, replace=replace, **kw)


def mark():
    """(V,) the weights of the body's mark, or zeros without one."""
    found = HS.mark_of(body)
    if found is None:
        return np.zeros(len(body.data.vertices))
    return np.array([next((g.weight for g in v.groups if g.group == found[0].index), 0.0) for v in body.data.vertices])


def state(obj):
    """All that the tool could change on a mesh object."""
    return ([[(g.group, g.weight) for g in v.groups] for v in obj.data.vertices], [g.name for g in obj.vertex_groups],
            [(m.name, m.show_viewport) for m in obj.modifiers], obj.hide_viewport, sorted(obj.keys()),
            str(HS.mark_of(obj)), [tuple(v.co) for v in obj.data.vertices])


def refused(label, why, *garments, **kw):
    before = state(body)
    result = find(*garments, **kw)
    check(f"refused, nothing changed: {label}", result == {"CANCELLED"} and why in report[0] and state(body) == before,
          report[0])


def texels(path):
    """The mask as Blender reads the file: (rows, columns) values 0 to 1, rows from the bottom up."""
    image = bpy.data.images.load(str(path), check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    w, h = image.size
    px = np.empty(w * h * image.channels, np.float32)
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)
    return px.reshape(h, w, -1)[..., 0]


def at_uvs(obj, image):
    """(vertex, the mask's value at its UV) of every face corner, so on each side of a seam; U is read in its tile, as
    Unreal does."""
    n = len(obj.data.loops)
    verts, uv = np.empty(n, np.int64), np.empty(n * 2, np.float32)
    obj.data.loops.foreach_get("vertex_index", verts)
    obj.data.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    h, w = image.shape
    x = np.floor((uv[:, 0] % 1.0) * w).astype(int) % w
    return verts, image[np.clip(np.floor(uv[:, 1] * h).astype(int), 0, h - 1), x]


def seams(obj):
    """(V,) bool: the vertices whose corners have several UVs: they lie on a seam."""
    uvs_of = [set() for _ in obj.data.vertices]
    for loop, d in zip(obj.data.loops, obj.data.uv_layers[0].data):
        uvs_of[loop.vertex_index].add((round(d.uv.x, 5), round(d.uv.y, 5)))
    return np.array([len(s) > 1 for s in uvs_of])


def export(folder, objs=(), **kw):
    """Export to Unreal; returns (result, the folder's file names)."""
    folder.mkdir(parents=True, exist_ok=True)
    result = run(bpy.ops.mfb.export_unreal, list(objs) or [arm], directory=str(folder), armature=arm.name,
                 animation=False, dna=False, **kw)
    return result, sorted(p.name for p in folder.iterdir())


# ---------------------------------------------------------------- a character made here: an arm along X, two bare rods

Z = 1.4
reset_scene()
mfb.register()
rig_data = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Ada_rig", rig_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for bone, parent, a, b in (("upperarm", None, (0, 0, Z), (0.45, 0, Z)),
                           ("lowerarm", "upperarm", (0.45, 0, Z), (0.9, 0, Z)),
                           ("near", "upperarm", (0.62, 0.067, Z), (0.7, 0.067, Z)),
                           ("far", "upperarm", (0.62, 0.4, Z), (0.7, 0.4, Z))):
    eb = rig_data.edit_bones.new(bone)
    eb.head, eb.tail, eb.parent = a, b, rig_data.edit_bones.get(parent) if parent else None
bpy.ops.object.mode_set(mode="OBJECT")
arm["mfb_role"] = "body"
xs = np.linspace(0.0, 0.9, 91)
dip = np.clip(1 - np.abs(xs - 0.74) / 0.03, 0, 1)
radii = 0.05 - 0.02 * dip ** 2 * (3 - 2 * dip)               # a groove 2 cm deep and 6 cm wide
v, f = tube(xs, radii)
parts = [len(v)]
for y in (0.067, 0.4):                                       # two rods 2 cm thick: one 7 mm from the arm, one far away
    rv, rf = tube(np.linspace(0.62, 0.7, 9), 0.01, y)
    f += [tuple(i + len(v) for i in face) for face in rf]
    v += rv
    parts.append(len(v))
body = new_mesh("body_lod0_mesh", v, f)
co = np.array(v)
limb, near_rod, far_rod = (np.searchsorted(parts, np.arange(len(v)), side="right") == i for i in range(3))
x = co[:, 0]
low = np.clip((x - 0.40) / 0.1, 0.0, 1.0)
paint(body, {"upperarm": limb * (1 - low), "lowerarm": limb * low, "near": near_rod, "far": far_rod})
uvs = body.data.uv_layers.new(name="UVMap")                  # the arm fills the upper half of the second tile
for poly in body.data.polygons:
    for loop, vert, side in zip(poly.loop_indices, poly.vertices, (0, 1, 1, 0)):
        if vert < parts[0]:                                  # `side`: the last face ends at u = 2, not back at 1
            uvs.data[loop].uv = (1 + (poly.vertices[0] % 24 + side) / 24, 0.5 + 0.5 * co[vert, 0] / 0.9)
        else:
            uvs.data[loop].uv = (1.2 + 0.1 * (vert % 24) / 24 + 0.4 * (vert >= parts[1]), 0.1 + 0.2 * co[vert, 0])
body["mfb_role"], body["mfb_mesh_index"] = "body", 0
body.parent = arm
body.modifiers.new("Armature", "ARMATURE").object = arm
bpy.context.view_layer.update()
check("the rig made here counts as a character", bind.character_mesh(arm, "body") == body)


def ring(a, b):
    """The arm's vertices from x = a to x = b."""
    return limb & (x > a - 1e-4) & (x < b + 1e-4)


# --- which skin a sleeve covers
sleeve = worn("Sleeve", *tube(np.linspace(0.3, 0.6, 31), 0.06))
# 10 mm above the skin, a line at 60 degrees goes 17.3 mm along it: the skin 2 cm in from each end sees only cloth
check("a sleeve marks the skin under its middle, not inside its open ends", find(sleeve) == {"FINISHED"}
      and np.array_equal(mark(), ring(0.32, 0.58)), report[0])
check("the report counts the marked vertices", f"Marked {ring(0.32, 0.58).sum()} of {len(co)} vertices" in report[0])
check("the body records the group and the garments", HS.mark_of(body)[0].name == "MFB Hidden Skin"
      and HS.mark_of(body)[1] == [sleeve])
steps = np.minimum(x - 0.31, 0.59 - x) / 0.03
check("Margin: the mark fades in from the edge over 3 cm", find(sleeve, margin=30.0) == {"FINISHED"}
      and np.allclose(mark(), np.where(ring(0.32, 0.58), np.clip(steps, 0, 1), 0), atol=1e-4))
check("once more: the mark is replaced, not added to", find(sleeve) == {"FINISHED"}
      and [g.name for g in body.vertex_groups].count("MFB Hidden Skin") == 1 and len(body.vertex_groups) == 5
      and np.array_equal(mark(), ring(0.32, 0.58)))

tight = worn("Tight", *tube(np.linspace(0.3, 0.6, 31), 0.048))
check("a sleeve 2 mm under the skin still covers its middle", find(tight) == {"FINISHED"}
      and mark()[ring(0.34, 0.56)].all() and not mark()[~ring(0.3, 0.6)].any(), report[0])
check("but not when looking from 1 mm under the skin", find(tight, depth=1.0) == {"FINISHED"} and not mark().any()
      and "cover no skin" in report[0], report[0])
check("and the earlier mark is gone", HS.mark_of(body) is None and "MFB Hidden Skin" not in body.vertex_groups
      and HS.PROP_MARK not in body)

loose = worn("Loose", *tube(np.linspace(0.1, 0.8, 71), 0.099))
check("a garment 49 mm away covers the skin", find(loose) == {"FINISHED"} and mark()[ring(0.25, 0.65)].all())
check("farther than Max Distance, it doesn't", find(loose, distance=48.0) == {"FINISHED"}
      and not mark()[limb].any())
for distance in (50.0, 0.1):                                 # parallel to the skin, so every direction meets it
    for off, covers in ((-0.02, True), (0.02, False)):
        at = worn("At", *tube(np.linspace(0.0, 0.7, 71), 0.05 + (distance + off) / 1000))
        find(at, distance=distance)
        check(f"Max Distance {distance:g} mm: a garment {distance + off:g} mm away {'covers' if covers else 'does not'}",
              mark()[ring(0.3, 0.4)].all() if covers else not mark()[limb].any())
        find(sleeve)
        bpy.data.objects.remove(at)
other = worn("Other", *tube(np.linspace(0.05, 0.2, 16), 0.06))
check("only the selected garments count", find(other) == {"FINISHED"} and np.array_equal(mark(), ring(0.07, 0.18)))
check("two garments together", find(other, sleeve) == {"FINISHED"}
      and np.array_equal(mark(), ring(0.07, 0.18) | ring(0.32, 0.58)) and set(HS.mark_of(body)[1]) == {other, sleeve})

cuff = worn("Cuff", *tube(np.linspace(0.70, 0.85, 16), 0.055))
check("in a groove of the body near the cuff, its walls close the view that the cuff leaves open",
      find(cuff) == {"FINISHED"} and mark()[ring(0.71, 0.84)].all() and not mark()[ring(0.0, 0.70)].any())

mitten = worn("Mitten", *tube(np.linspace(0.8, 1.1, 31), 0.06))
check("the skin along the body's own open edge stays, where another mesh goes on", find(mitten) == {"FINISHED"}
      and np.array_equal(mark(), ring(0.82, 0.89)))

# --- garments are read as they are exported
half = worn("Half", *tube(np.linspace(0.3, 0.6, 31), 0.06, around=0.5))
half.modifiers.new("Mirror", "MIRROR").use_axis = (False, False, True)
bpy.context.view_layer.update()
shown = half.evaluated_get(bpy.context.evaluated_depsgraph_get())
up = co[:, 2] > Z + 0.03
check("a live Mirror: only the side in its own mesh is marked", len(shown.data.vertices) > len(half.data.vertices)
      and find(half) == {"FINISHED"} and mark()[ring(0.34, 0.56) & up].all()
      and not mark()[co[:, 2] < Z].any(), report[0])
check("and the modifier is named", "Half was read without its modifiers Mirror" in report[0])
second = bpy.data.objects.new("Prop", bpy.data.armatures.new("Prop"))
bpy.context.scene.collection.objects.link(second)
extra = sleeve.modifiers.new("ToProp", "ARMATURE")
extra.object = second
check("an Armature modifier on another rig, which the FBX leaves out, is named too", find(sleeve) == {"FINISHED"}
      and "Sleeve was read without its modifiers ToProp" in report[0], report[0])
extra.object = None
check("one without a rig does nothing, and isn't", find(sleeve) == {"FINISHED"} and "without its" not in report[0])
sleeve.modifiers.remove(extra)
sleeve.shape_key_add(name="Basis")
away = sleeve.shape_key_add(name="Away")
away.data.foreach_set("co", (np.array([p.co for p in sleeve.data.vertices]) + [0, 0, 0.5]).ravel())
away.value = 1.0
check("a shape key's value stays in Blender: the garment is read at its basis", find(sleeve) == {"FINISHED"}
      and np.array_equal(mark(), ring(0.32, 0.58)) and "shape keys Away at 0" in report[0], report[0])
sleeve.shape_key_clear()


def bend(name, **channels):
    pb = arm.pose.bones[name]
    pb.rotation_mode = "XYZ"
    for k, value in channels.items():
        setattr(pb, k, value)
    bpy.context.view_layer.update()


# --- in a pose
bend("lowerarm", rotation_euler=(0, 0, math.radians(25)))
ev = sleeve.evaluated_get(bpy.context.evaluated_depsgraph_get())
posed = np.array([ev.matrix_world @ p.co for p in ev.data.vertices])
cloth = HS._Cloth(bpy.context, arm, [sleeve])
check("the garment is read as the rig poses it", np.abs(cloth.points - posed).max() < 1e-6
      and np.abs(posed - cloth.rest).max() > 0.04, f"{np.abs(cloth.points - posed).max():.1e} m off")
check("in the bent pose, the same skin is under the sleeve", find(sleeve) == {"FINISHED"}
      and mark()[ring(0.34, 0.56)].all() and not mark()[~ring(0.3, 0.6)].any())
shown = mark()
body.hide_viewport = True
check("also with the body disabled in the viewport, which it stays", find(sleeve) == {"FINISHED"}
      and np.array_equal(mark(), shown) and body.hide_viewport)
body.hide_viewport = False
bend("lowerarm", rotation_euler=(0, 0, 0))

snug = worn("Snug", *tube(np.linspace(0.58, 0.72, 15), 0.052))
check("a bare rod 5 mm from a sleeve isn't covered by it", find(snug) == {"FINISHED"}
      and mark()[ring(0.6, 0.7)].all() and not mark()[near_rod].any())
bend("far", location=arm.data.bones["far"].matrix_local.to_3x3().inverted() @ Vector((0, -0.467, 0)))
ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
check("(the far rod now stands 5 mm from the sleeve's other side)",
      abs(max(ev.data.vertices[i].co.y for i in np.flatnonzero(far_rod).tolist()) + 0.057) < 1e-5)
check("nor is one brought there by the pose", find(snug) == {"FINISHED"} and mark()[ring(0.6, 0.7)].all()
      and not mark()[far_rod].any())
bend("far", location=(0, 0, 0))

arm.location = (900.0, 0, 0)
bpy.context.view_layer.update()
check("the same mark 900 m from the origin", find(sleeve) == {"FINISHED"} and np.array_equal(mark(), ring(0.32, 0.58)))
arm.location = (0, 0, 0)
bpy.context.view_layer.update()

# --- the body hidden, and the group's owner
body.hide_set(True)
check("with the body hidden by its eye", find(sleeve) == {"FINISHED"} and np.array_equal(mark(), ring(0.32, 0.58)))
body.hide_set(False)
find(tight, depth=1.0)                                       # no mark left
paint(body, {"MFB Hidden Skin": 0.25})
check("a vertex group of that name made by someone else stays", find(sleeve) == {"FINISHED"}
      and HS.mark_of(body)[0].name == "MFB Hidden Skin.001" and np.array_equal(mark(), ring(0.32, 0.58))
      and all(abs(body.vertex_groups["MFB Hidden Skin"].weight(i) - 0.25) < 1e-6 for i in range(len(co))))
find(sleeve)
check("also when the mark is replaced", HS.mark_of(body)[0].name == "MFB Hidden Skin.001"
      and "MFB Hidden Skin" in body.vertex_groups)
body.vertex_groups.remove(body.vertex_groups["MFB Hidden Skin"])
find(sleeve)
find(sleeve)                                                 # the mark has its plain name again


def holds(name, weight):
    """True if the group is there with `weight` on every vertex."""
    vg = body.vertex_groups.get(name)
    return vg is not None and all(any(g.group == vg.index and abs(g.weight - weight) < 1e-6 for g in v.groups)
                                  for v in body.data.vertices)


def same(name, weights):
    return name in body.vertex_groups and np.array_equal(bind._group_mask(body, name), weights)


NAMES = ("MFB Hidden Skin", "MFB Hidden Skin.001")
made = mark()
for label, weights in (("unchanged", made), ("corrected by hand", np.where(np.arange(len(co)) < 9, 0.75, made)),
                       ("deleted, and made again with the same weights", made),
                       ("deleted, and another made under its name", np.full(len(co), 0.5)),
                       ("renamed, and another made under its name", np.full(len(co), 0.5))):
    if label.startswith("deleted"):
        body.vertex_groups.remove(HS.mark_of(body)[0])
    if label.startswith("renamed"):
        HS.mark_of(body)[0].name = "Mine"
    if label != "unchanged":
        paint(body, {NAMES[0]: weights})
    done = find(sleeve, replace=False)
    check(f"the earlier mark's group {label}: the next mark leaves it alone", done == {"FINISHED"}
          and same(NAMES[0], weights) and HS.mark_of(body)[0].name == NAMES[1] and np.array_equal(mark(), made)
          and body.vertex_groups.active == HS.mark_of(body)[0]
          and "MFB Hidden Skin stays, and is no longer the mark" in report[0], report[0])
    body.vertex_groups.remove(body.vertex_groups[NAMES[0]])
    check("with Replace, the mark's own group goes", find(sleeve) == {"FINISHED"} and np.array_equal(mark(), made)
          and HS.mark_of(body)[0].name == NAMES[0] and NAMES[1] not in body.vertex_groups
          and "stays" not in report[0], report[0])
check("the renamed mark stayed", same("Mine", made))


class Dialog:
    """The operator's dialog, which Blender can't open in the background: its own invoke and draw, run on a stand-in.
    `given` is what they leave for execute."""
    window_manager = SimpleNamespace(invoke_props_dialog=lambda op, width: {"RUNNING_MODAL"})

    def __init__(self, armature, garment):
        self.garment, self.op = garment, SimpleNamespace(armature=armature.name, opened_on="", earlier="")
        with bpy.context.temp_override(selected_objects=[garment], active_object=garment, object=garment):
            HS.MFB_OT_find_covered_skin.invoke(self.op, self, None)
        self.given = {"opened_on": self.op.opened_on, "earlier": self.op.earlier}

    def __getattr__(self, name):
        return getattr(bpy.context, name)

    def offers(self, armature):
        """The label of the Replace box with `armature` as Rig, or "" when there is none."""
        labels = {}
        self.op.armature = armature.name
        self.op.layout = SimpleNamespace(prop_search=lambda *a: None,
                                         prop=lambda op, name, text="": labels.update({name: text}))
        with bpy.context.temp_override(selected_objects=[self.garment], active_object=self.garment,
                                       object=self.garment):
            HS.MFB_OT_find_covered_skin.draw(self.op, self)
        return labels.get("replace", "")


dialog = Dialog(arm, sleeve)
check("the dialog offers to Replace the mark's group", dialog.offers(arm) == f"Replace {NAMES[0]}")
check("and Replace deletes it", find(sleeve, **dialog.given) == {"FINISHED"} and HS.mark_of(body)[0].name == NAMES[0]
      and NAMES[1] not in body.vertex_groups and "stays" not in report[0], report[0])
HS.mark_of(body)[0].name = "Renamed"
body[HS.PROP_MARK]["group"] = "Renamed"
check("Replace deletes only the group its dialog named", find(sleeve, **dialog.given) == {"FINISHED"}
      and same("Renamed", made) and HS.mark_of(body)[0].name == NAMES[0], report[0])
body.vertex_groups.remove(body.vertex_groups["Renamed"])

# a second character, marked too: its group has the same name, and corrections of its own
bea, bea_body = arm.copy(), body.copy()
bea.data, bea_body.data = arm.data.copy(), body.data.copy()
bea.name = "Bea_rig"
for obj in (bea, bea_body):
    bpy.context.scene.collection.objects.link(obj)
bea_body.parent = bea
bea_body.modifiers["Armature"].object = bea
bea_sleeve = new_mesh("Bea_sleeve", *tube(np.linspace(0.3, 0.6, 31), 0.06))
assert run(bpy.ops.mfb.bind_to_body, [bea_sleeve], armature=bea.name) == {"FINISHED"}, report[0]
theirs = np.where(np.arange(len(co)) < 9, 0.75, made)
paint(bea_body, {NAMES[0]: theirs})


def find_on_bea(**given):
    """Find Covered Skin on the second character with Replace ticked; True if its earlier mark's group stayed."""
    done = run(bpy.ops.mfb.find_covered_skin, [bea_sleeve], armature=bea.name, margin=0.0, replace=True, **given)
    now = HS.mark_of(bea_body)[0].name
    kept = now == NAMES[1] and np.array_equal(bind._group_mask(bea_body, NAMES[0]), theirs)
    if now == NAMES[1]:                                      # back to the mark with corrections
        bea_body.vertex_groups.remove(bea_body.vertex_groups[NAMES[1]])
        bea_body[HS.PROP_MARK]["group"] = NAMES[0]
    return done == {"FINISHED"} and kept


check("(both characters are marked, in groups of the same name)", HS.mark_of(body)[0].name == NAMES[0]
      and HS.mark_of(bea_body)[0].name == NAMES[0] and bind.character_mesh(bea, "body") == bea_body)
dialog = Dialog(arm, bea_sleeve)
check("Rig changed in the dialog: it no longer offers Replace", dialog.offers(arm) == f"Replace {NAMES[0]}"
      and dialog.offers(bea) == "" and dialog.offers(arm) != "")
before = state(body)
check("and Replace, ticked for the first character, leaves the other's mark alone", find_on_bea(**dialog.given)
      and "MFB Hidden Skin stays" in report[0] and state(body) == before, report[0])
record = body[HS.PROP_MARK].to_dict()
del body[HS.PROP_MARK]
dialog = Dialog(arm, bea_sleeve)
check("also when the first one had no mark", dialog.offers(arm) == "" and find_on_bea(**dialog.given), report[0])
body[HS.PROP_MARK] = record
check("with its own dialog, Replace deletes it", not find_on_bea(**Dialog(bea, bea_sleeve).given)
      and HS.mark_of(bea_body)[0].name == NAMES[0] and NAMES[1] not in bea_body.vertex_groups
      and np.array_equal(bind._group_mask(bea_body, NAMES[0]), made) and "stays" not in report[0], report[0])
for obj in (bea_sleeve, bea_body, bea):
    bpy.data.objects.remove(obj)
check("(the first character's mark is as it was)", state(body) == before)
body.vertex_groups.remove(body.vertex_groups["Mine"])
check("a run that covers nothing leaves it too, and there is no mark any more",
      find(tight, depth=1.0, replace=False) == {"FINISHED"} and HS.mark_of(body) is None and same(NAMES[0], made)
      and "cover no skin" in report[0] and "MFB Hidden Skin stays" in report[0], report[0])
body.vertex_groups.remove(body.vertex_groups[NAMES[0]])
check("the character's own meshes are left out", find(sleeve, body) == {"FINISHED"}
      and HS.mark_of(body)[1] == [sleeve] and "body_lod0_mesh is a mesh of a character" in report[0], report[0])

# --- refusals
refused("no garment selected", "Select the garments", body)
bare = new_mesh("Bare", *tube(np.linspace(0.3, 0.6, 31), 0.06))
refused("a garment that isn't bound", "Bare isn't skinned to Ada_rig", bare)
holed = worn("Holed", *tube(np.linspace(0.3, 0.6, 31), 0.06))
for vg in holed.vertex_groups:
    vg.remove([7])
refused("a garment with a vertex without weight", "1 vertex of Holed has no weight", sleeve, holed)
wire = worn("Wire", [(0.4, 0, Z + 0.06), (0.5, 0, Z + 0.06)], [])
refused("a garment without faces, beside another", "Wire has no faces", sleeve, wire)
room = bpy.data.collections.new("Room")
bpy.context.scene.collection.children.link(room)
bpy.context.scene.collection.objects.unlink(other)
room.objects.link(other)
bpy.context.view_layer.layer_collection.children["Room"].exclude = True
refused("a garment in an excluded collection", "Other isn't in the view layer", other)
bpy.context.view_layer.layer_collection.children["Room"].exclude = False
twin = bpy.data.objects.new("Twin", body.data)
refused("a body that shares its mesh", "shares its mesh", sleeve)
bpy.data.objects.remove(twin)
extra = body.modifiers.new("Triangulate", "TRIANGULATE")
refused("a body with a modifier that can reorder its vertices", "change or reorder its vertices", sleeve)
body.modifiers.remove(extra)
kept_uv = np.empty(len(body.data.loops) * 2, np.float32)
uvs = body.data.uv_layers[0]
uvs.data.foreach_get("uv", kept_uv)
body.data.uv_layers.remove(uvs)
refused("a body without a UV map", "no UV map", sleeve)
body.data.uv_layers.new(name="UVMap").data.foreach_set("uv", kept_uv)

# ---------------------------------------------------------------- the mask
MASK = "Ada_body_hidden_faces.png"
find(sleeve)
result, files = export(OUT / "all")
check("Export to Unreal writes the mask next to the FBX", result == {"FINISHED"} and files == ["Ada.fbx", MASK]
      and MASK in report[0] and "changed by hand" not in report[0], f"{files} {report[0]}")
image = texels(OUT / "all" / MASK)
verts, value = at_uvs(body, image)
check("it is black where the skin is marked, white elsewhere", image.shape == (HS.SIZE, HS.SIZE)
      and value[ring(0.33, 0.57)[verts]].max() == 0.0 and value[~ring(0.31, 0.59)[verts]].min() == 1.0)
edge_u = image[int((0.5 + 0.5 * 0.45 / 0.9) * HS.SIZE)]
check("all the way around, the tile's edges included", edge_u.max() == 0.0)
low_half = image[:HS.SIZE // 2 - HS.H.PAD - 1]
check("the arm is in the image's upper half: nothing is black below", low_half.min() == 1.0)
group = HS.mark_of(body)[0]
body.vertex_groups.remove(group)
paint(body, {"MFB Hidden Skin": far_rod})                    # somebody else's: nothing tells it from a corrected mark
export(OUT / "remade")
verts, value = at_uvs(body, texels(OUT / "remade" / MASK))
check("another group under the mark's name is used as the mark, and the report says it was changed",
      value[far_rod[verts]].max() == 0.0 and value[limb[verts]].min() == 1.0
      and "from the vertex group MFB Hidden Skin, changed by hand since Find Covered Skin" in report[0], report[0])
find(sleeve)
group = HS.mark_of(body)[0]
patch = [i for i in np.flatnonzero(ring(0.44, 0.46)).tolist() if 10 <= i % 24 <= 14]
group.add(patch, 0.0, "REPLACE")
export(OUT / "all")
verts, value = at_uvs(body, texels(OUT / "all" / MASK))
check("a correction painted in the mark goes into the mask, and is named", value[np.isin(verts, patch)].min() > 0.95
      and value[ring(0.36, 0.40)[verts]].max() == 0.0 and "changed by hand since Find Covered Skin" in report[0])
result, files = export(OUT / "garment", [sleeve], selected_only=True)
check("with Selected Meshes Only, the garment alone is enough", result == {"FINISHED"} and files == ["Ada.fbx", MASK])

# --- exports that would leave a hole
find(sleeve, other)
export(OUT / "part")
before = (OUT / "part" / MASK).read_bytes()
find(sleeve, loose)
result, files = export(OUT / "part", [sleeve], selected_only=True)
check("one of the garments isn't exported: no new mask, and the earlier one is named", result == {"FINISHED"}
      and (OUT / "part" / MASK).read_bytes() == before
      and "No body mask written: Loose isn't in this export" in report[0]
      and f"{MASK} there is from an earlier export" in report[0], report[0])
result, files = export(OUT / "fresh", [sleeve], selected_only=True)
check("in a new folder, nothing about an earlier mask", files == ["Ada.fbx"] and "No body mask" in report[0]
      and "earlier" not in report[0], report[0])
modifier = next(m for m in loose.modifiers if m.type == "ARMATURE")
modifier.use_vertex_groups, modifier.use_bone_envelopes = False, True
result, files = export(OUT / "envelopes")
check("a garment bound by envelopes only: no mask, and the reason", files == ["Ada.fbx"]
      and "Loose isn't skinned to Ada_rig" in report[0], report[0])
modifier.use_vertex_groups, modifier.use_bone_envelopes = True, False
kept = [(loose.vertex_groups[g.group], g.weight) for g in loose.data.vertices[3].groups]
for vg, _ in kept:
    vg.remove([3])
result, files = export(OUT / "bare")
check("a garment vertex without weight: no mask, and the reason", files == ["Ada.fbx"]
      and "1 vertex of Loose has no weight" in report[0], report[0])
for vg, w in kept:
    vg.add([3], w, "REPLACE")
check("put right, the mask is written again, without a word", export(OUT / "bare")[1] == ["Ada.fbx", MASK]
      and "changed since" not in report[0])
before = (OUT / "bare" / MASK).read_bytes()

# --- a garment that isn't what it was when the skin was marked
arm.location = (3.0, -2.0, 0.5)
bpy.context.view_layer.update()
export(OUT / "moved")
check("the character moved: nothing to say about the garments", "changed since" not in report[0])
arm.location = (0, 0, 0)
loose.location.x += 0.05
bpy.context.view_layer.update()
result, files = export(OUT / "slid")
check("a garment moved on the rig: the mask is written, with a warning", files == ["Ada.fbx", MASK]
      and "Loose changed since the covered skin was marked: run Find Covered Skin again" in report[0], report[0])
loose.location.x -= 0.05
bpy.context.view_layer.update()
kept = loose.data.copy()
for v in loose.data.vertices:                                # the same sleeve, at a scale of 0.01
    v.co = v.co * 100
loose.scale = (0.01, 0.01, 0.01)
bpy.context.view_layer.update()
find(sleeve, loose)
check("a garment with an unapplied scale: nothing to say", export(OUT / "scaled")[1] == ["Ada.fbx", MASK]
      and "changed since" not in report[0], report[0])
loose.scale.x = 0.0095                                       # its cuff goes from x = 0.8 to 0.76
bpy.context.view_layer.update()
check("made 5% shorter by its scale: a warning", export(OUT / "scaled")[1] == ["Ada.fbx", MASK]
      and "Loose changed since" in report[0], report[0])
for v, w in zip(loose.data.vertices, kept.vertices):
    v.co = w.co
loose.scale = (1, 1, 1)
bpy.context.view_layer.update()
find(sleeve, loose)
export(OUT / "bare")
before = (OUT / "bare" / MASK).read_bytes()
whole = loose.data.copy()
for label, keep in (("shortened", lambda c: c.x > 0.4), ("emptied of its faces", lambda c: False)):
    bm = bmesh.new()
    bm.from_mesh(whole)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f.calc_center_median())], context="FACES_ONLY")
    bm.to_mesh(loose.data)
    bm.free()
    result, files = export(OUT / "bare")
    if label == "shortened":
        check("a shortened garment: the mask is written, with a warning", MASK in files
              and "Loose changed since" in report[0], report[0])
    else:
        check("a garment without faces any more: no mask, and the earlier one is named",
              "No body mask written: Loose has no faces" in report[0] and f"{MASK} there is from" in report[0]
              and (OUT / "bare" / MASK).read_bytes() == before, report[0])
bm = bmesh.new()
bm.from_mesh(whole)
bm.to_mesh(loose.data)
bm.free()
check("as it was again, no warning", export(OUT / "bare")[1] == ["Ada.fbx", MASK] and "changed since" not in report[0])
result, files = export(OUT / "dna_only", character=False)
check("without the character FBX, no mask and no warning", files == [] and "mask" not in report[0], report[0])

bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "ada.blend"))
bpy.ops.wm.open_mainfile(filepath=str(OUT / "ada.blend"))
arm, body, sleeve, loose = (bpy.data.objects[n] for n in ("Ada_rig", "body_lod0_mesh", "Sleeve", "Loose"))
check("saved and opened again: the mark and its garments are there", HS.mark_of(body)[1] == [sleeve, loose]
      and export(OUT / "reopened")[1] == ["Ada.fbx", MASK])
for c in list(loose.users_collection):                       # what deleting it in the interface does
    c.objects.unlink(loose)
sent = export_meshes(arm, bpy.context.scene)[0]
check("a deleted garment that the mark keeps in the file isn't exported", loose.name in bpy.data.objects
      and loose.parent == arm and loose not in sent and {sleeve, body} <= set(sent))
result, files = export(OUT / "deleted")
check("and no mask is written without it", files == ["Ada.fbx"]
      and "a garment it was made with was deleted" in report[0], report[0])
bpy.data.objects.remove(loose)
check("nor once it is gone from the file", export(OUT / "deleted")[1] == ["Ada.fbx"] and "was deleted" in report[0])
body.vertex_groups.remove(HS.mark_of(body)[0])
result, files = export(OUT / "no_mark")
check("the vertex group removed: no mark, the export is as before", files == ["Ada.fbx"] and "mask" not in report[0],
      report[0])
result, files = export(OUT / "bare")
check("but an earlier mask in the folder is named", f"{MASK} there is from an earlier export" in report[0], report[0])
find(sleeve)
HS.mark_of(body)[0].add(range(len(body.data.vertices)), 0.0, "REPLACE")
check("a mark painted away counts as none", export(OUT / "painted_away")[1] == ["Ada.fbx"] and "mask" not in report[0])

find(sleeve)
for o in bpy.data.objects:
    o.select_set(o in (arm, body, sleeve))
bpy.context.view_layer.objects.active = arm
bpy.ops.object.duplicate()
copies = {o.name.split(".")[0]: o for o in bpy.context.selected_objects}
check("a duplicated character's mark names its own garment",
      HS.mark_of(copies["body_lod0_mesh"])[1] == [copies["Sleeve"]] and HS.mark_of(body)[1] == [sleeve])


# ---------------------------------------------------------------- on Epic's archetype
def touched(tris, size):
    """For triangles in texels (T, 3, 2): (t, x, y) of every texel each one touches, its edges included."""
    low_ = np.clip(np.floor(tris.min(axis=1)).astype(int), 0, size - 1)
    box = np.clip(np.floor(tris.max(axis=1)).astype(int), 0, size - 1) - low_ + 1
    count = box[:, 0] * box[:, 1]
    t = np.repeat(np.arange(len(tris)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    cx, cy = low_[t, 0] + k % box[t, 0], low_[t, 1] + k // box[t, 0]
    hit = np.ones(len(t), bool)
    middle = tris.mean(axis=1)
    for i in range(3):                                       # apart when an edge has the whole texel on its outer side
        p, e = tris[:, i], tris[:, (i + 1) % 3] - tris[:, i]
        normal = np.c_[e[:, 1], -e[:, 0]]
        normal *= np.where(((middle - p) * normal).sum(axis=1) > 0, -1.0, 1.0)[:, None]
        n = normal[t]
        hit &= np.minimum(n[:, 0], 0) + np.minimum(n[:, 1], 0) + (cx - p[t, 0]) * n[:, 0] + (cy - p[t, 1]) * n[:, 1] <= 0
    return t[hit], cx[hit], cy[hit]


def removed(obj, image):
    """(T, 3) the triangles of a body mesh, and (T,) which Unreal removes: every texel they touch is 0.1 or less."""
    me = obj.data
    me.calc_loop_triangles()
    size = len(image)
    layer = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", layer)
    layer = layer.reshape(-1, 2)
    corners = np.array([t.loops for t in me.loop_triangles])
    uv = layer[corners].astype(np.float64)
    uv[..., 0] -= np.floor(uv[..., 0].mean(axis=1, keepdims=True))
    t, cx, cy = touched(uv * size, size)
    gone = np.ones(len(uv), bool)
    gone[t[image[cy, cx] > 0.1]] = False
    return np.array([t.vertices for t in me.loop_triangles]), gone


if args:
    from mathutils.bvhtree import BVHTree
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder
    from mfb.core import penetration as P
    folder, out = args[0], Path(args[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reset_scene()
    scan = scan_folder(folder)
    arm = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="G", blend_shapes=False, materials=False,
                                   lods=[0, 1, 2, 3]))["armatures"]["body"]
    body = bind.character_mesh(arm, "body")
    co = bind._world_points(body)
    tris = bind._triangles(body)
    normals = P._unit(P.Skin(co, tris, np.zeros(len(co), int), 0.0).vertex_normals)
    wearing = (co[:, 2] > 0.95) & (np.abs(co[:, 0]) < 0.33)  # a T-shirt: the body's own faces, 6 mm out
    index = np.cumsum(wearing) - 1
    faces = [[index[i] for i in p.vertices] for p in body.data.polygons if all(wearing[i] for i in p.vertices)]
    tee = worn("Tee", (co + 0.006 * normals)[wearing], faces)
    points = bind._world_points(tee)
    rim = points[P.open_vertices(bind._triangles(tee), len(points))]
    inside = np.flatnonzero(wearing)
    deep = inside[np.array([np.linalg.norm(rim - p, axis=1).min() > 0.05 for p in co[inside]])]
    find(tee)
    share = (mark()[deep] > 0).mean()
    check("archetype: a T-shirt covers the skin more than 5 cm inside its edges, but for the armpits' folds",
          share > 0.97, f"{100 * share:.1f}% of {len(deep)} vertices")
    check("archetype: and none outside it", not mark()[~wearing].any())

    check("archetype: the same with a margin, for the mask", find(tee, margin=10.0) == {"FINISHED"}, report[0])
    result, files = export(out / "mask", [tee], selected_only=True, skeleton="BODY")
    check("archetype: a Body Only export of the T-shirt writes the mask", result == {"FINISHED"}
          and "G_body_hidden_faces.png" in files, report[0])
    image = texels(out / "mask" / "G_body_hidden_faces.png")
    verts, value = at_uvs(body, image)
    off = np.abs(value - (1 - mark())[verts])
    edge = (seams(body) & (mark() > 0))[verts]
    check("archetype: on each side of the body's seams too", edge.any() and np.quantile(off[edge], 0.99) < 0.1,
          f"99% of {edge.sum()} corners within {np.quantile(off[edge], 0.99):.3f}, largest {off[edge].max():.3f}")
    check("archetype: the mask holds the mark at LOD 0's UVs", np.quantile(off, 0.99) < 0.1 and np.median(off) < 0.005,
          f"99% within {np.quantile(off, 0.99):.3f}, largest {off.max():.3f}")
    tree = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
    lods = {o.data.name.split(".")[0]: o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "body"}
    for lod in range(4):
        mesh = lods[f"body_lod{lod}_mesh"]
        there = bind._world_points(mesh)
        hits = [tree.find_nearest(p) for p in there.tolist()]
        corners = tris[[h[2] for h in hits]]
        bary = P.barycentric(np.array([h[0] for h in hits]), *(co[corners[:, i]] for i in range(3)))
        want = (bary * mark()[corners]).sum(axis=1)          # LOD 0's mark where this LOD's vertices stand
        if lod:
            verts, value = at_uvs(mesh, image)
            off = np.abs(value - (1 - want)[verts])
            edge = (seams(mesh) & (want > 0))[verts]
            check(f"archetype: the mask holds the same mark at LOD {lod}'s UVs, each side of the seams included",
                  np.quantile(off, 0.95) < 0.15 and edge.any() and np.quantile(off[edge], 0.95) < 0.15,
                  f"95% within {np.quantile(off, 0.95):.3f}, largest {off.max():.3f}; on the seams, 95% of "
                  f"{edge.sum()} corners within {np.quantile(off[edge], 0.95):.3f}, largest {off[edge].max():.3f}")
        triangles, gone = removed(mesh, image)
        whole = (want[triangles] > 0.999).all(axis=1)
        check(f"archetype: at LOD {lod}, the triangles Unreal removes are covered, and those whole in the mark go",
              gone.any() and want[triangles[gone]].min() > 0.75 and gone[whole].mean() > 0.95,
              f"{gone.sum()} of {len(gone)} removed, lowest mark there {want[triangles[gone]].min():.2f}; "
              f"{100 * gone[whole].mean():.1f}% of {whole.sum()} whole ones")

    face_bone = next(b.name for b in arm.data.bones if b.name.startswith("FACIAL_"))
    for vg in tee.vertex_groups:
        vg.remove([5])
    tee.vertex_groups.new(name=face_bone).add([5], 1.0, "REPLACE")
    result, files = export(out / "body_only", [tee], selected_only=True, skeleton="BODY")
    check("archetype: a vertex that loses its weights with Body Only: no mask, and the reason", files == ["G.fbx"]
          and "1 vertex of Tee has no weight on the exported bones" in report[0], report[0])
    result, files = export(out / "full", [tee], selected_only=True, skeleton="FULL")
    check("archetype: with the Full skeleton it keeps them: the mask is written",
          files == ["G.fbx", "G_body_hidden_faces.png"], report[0])
temp.cleanup()

"""Headless test of Ring Fit (blender/rings.py) on an assembled MetaHuman body.

blender -b --factory-startup --python-exit-code 1 --python tests/blender_rings_test.py -- <ArchetypeDNA folder> <out folder>

A ring with a stone, made somewhere else in the scene (turned, scaled), is fitted on the base of the left ring finger:
it goes round the finger between its knuckles, with its axis along it, clear of the skin by the gap and no more, its
stone towards the back of the hand, parented to the rig and weighted fully to ring_01_l. Posed, it turns with the
joint and keeps its shape. Turn puts the stone round the finger; three rings go side by side on a finger of the right
hand; the thumb's tip takes one. The thumb's middle and a mesh without a hole are refused, changing nothing. Refit
sizes a ring again after its finger grows, and every ring of a selected rig. A ring of six sides is fitted. Bind to Body
leaves rings and made nails alone, and after Apply Body each kind has its own advice. The rings are exported with the
rig.
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Euler
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
from _character import shirt  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, body_ui, export_ue, nail_maker, refit, rings  # noqa: E402
from mfb.blender import meshio as MIO  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import ring as R  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
Path(out).mkdir(parents=True, exist_ok=True)
results = []
MM = 1000.0                                             # assembled in metres
GAP = 0.3


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


reset_scene()
mfb.register()
scan = scan_folder(folder)
arm = assemble(AssembleOptions(body_dna=scan.body, name="R", blend_shapes=False, materials=False))["armatures"]["body"]
body = bind.character_mesh(arm, "body")
scene = bpy.context.scene
check("a body is assembled", arm is not None and body is not None, body and body.name)


def ring_mesh(name, stone=True, major=1.0, minor=0.12, n=48, k=10):
    """A torus around its own z with a stone on +x, placed away from the character."""
    verts, faces = [], []
    for i in range(n):
        a = 2 * math.pi * i / n
        for j in range(k):
            b = 2 * math.pi * j / k
            verts.append(((major + minor * math.cos(b)) * math.cos(a), (major + minor * math.cos(b)) * math.sin(a),
                          minor * math.sin(b)))
            faces.append((i * k + j, ((i + 1) % n) * k + j, ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k))
    if stone:
        s = len(verts)
        verts += [(major + 0.5, 0.0, 0.0), (major + 0.1, 0.2, 0.15), (major + 0.1, -0.2, 0.15),
                  (major + 0.1, 0.0, -0.2)]
        faces += [(s, s + 1, s + 2), (s, s + 2, s + 3), (s, s + 3, s + 1), (s + 1, s + 3, s + 2)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    obj.location = (0.4, -0.6, 1.3)
    obj.rotation_euler = Euler((0.5, 0.2, 1.2))
    obj.scale = (0.006, 0.006, 0.006)
    bpy.context.view_layer.update()
    return obj


def select(*objs, active=None):
    for o in scene.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = active or objs[0]


def world(obj):
    co = MIO.positions(obj.data, np.float64)
    m = np.array(obj.matrix_world, np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def evaluated(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        co = MIO.positions(me, np.float64)
    finally:
        ev.to_mesh_clear()
    m = np.array(obj.matrix_world, np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def joint(name):
    return np.array(arm.matrix_world @ arm.data.bones[name].head_local)


def shape_in_world(obj):
    me = obj.data
    return R.ring_shape(world(obj), MIO.edges(me), MIO.triangles(me))


def stone_dir(obj, shape):
    """From the hole's middle towards the stone's tip, square to the ring's axis."""
    tip = world(obj)[-4]
    return R.towards(tip - shape.centre, shape.axis)


def groups(obj):
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: g.weight for g in v.groups} for v in obj.data.vertices]


def run(op, **kw):
    """The operator's result; a refusal (an error report) is {"CANCELLED"}, its message in `last`."""
    try:
        return op("EXEC_DEFAULT", **kw)
    except RuntimeError as e:
        last[0] = str(e)
        return {"CANCELLED"}


last = [""]


def fit(objs, **kw):
    select(*objs, arm)
    return run(bpy.ops.mfb.fit_ring, armature=arm.name, **kw)


# the skin at rest, for clearance
deps = bpy.context.evaluated_depsgraph_get()
skin = world(body)
body.data.calc_loop_triangles()
tree = BVHTree.FromPolygons(skin.tolist(), MIO.triangles(body.data).tolist(), all_triangles=True)


def clearance_mm(points):
    """Signed distance of each point to the body's skin (negative under it), in mm."""
    out = []
    for p in points:
        loc, normal, _, dist = tree.find_nearest(p.tolist())
        out.append(math.copysign(dist, float(np.dot(p - np.array(loc), np.array(normal)))) * MM)
    return np.array(out)


# ------------------------------------------------------------------------------- one ring, the left ring finger

ring = ring_mesh("Wedding")
r = fit([ring], side="L", finger="RING", segment="BASE", slide=0.5, gap_mm=GAP)
check("Fit Ring fits the ring on the base of the left ring finger", r == {"FINISHED"}, r)
mods = [m for m in ring.modifiers if m.type == "ARMATURE"]
check("it is parented to the rig, with an Armature modifier on it", ring.parent == arm and len(mods) == 1
      and mods[0].object == arm and ring.get("mfb_bound"), (ring.parent, mods))
g = groups(ring)
check("every vertex is weighted fully to ring_01_l, and only to it",
      all(w == {"ring_01_l": 1.0} for w in g), g[:2])
link = rings._link(ring)
check("it remembers the rig and the options", link is not None and link["rig"] == arm and link["finger"] == "RING"
      and link["segment"] == "BASE" and link["side"] == "L" and abs(link["gap_mm"] - GAP) < 1e-6
      and link["joint"] == "ring_01_l", link and dict(link))
shape = shape_in_world(ring)
a, b = joint("ring_01_l"), joint("ring_02_l")
axis = (b - a) / np.linalg.norm(b - a)
t = float((shape.centre - a) @ axis) / float(np.linalg.norm(b - a))
off = float(np.linalg.norm(np.cross(shape.centre - a, axis))) * MM
check("it sits between the knuckles, on the finger", 0.5 < t < 1.0 and off < 4.0, f"t={t:.2f}, {off:.1f} mm off")
check("its axis is along the finger", abs(float(shape.axis @ axis)) > 0.9999, float(shape.axis @ axis))
inside = 2 * shape.inner * MM
check("its inside is a ring size (14 to 20 mm across)", 14.0 < inside < 20.0, f"{inside:.2f} mm")
c = clearance_mm(world(ring))
check("no vertex of the ring is under the skin; the nearest is about the gap from it", c.min() > 0.0 and c.min() < 1.0,
      f"nearest {c.min():.3f} mm (gap {GAP} mm)")
mcp = joint("ring_01_mcp_l") - a
up = R.towards(mcp, axis)
check("its stone faces the back of the hand", float(stone_dir(ring, shape) @ up) > 0.9,
      float(stone_dir(ring, shape) @ up))

# posed: it turns with the joint and keeps its shape
rest = world(ring)
pb = arm.pose.bones["ring_01_l"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = (0.0, 0.0, math.radians(50))
arm.pose.bones["hand_l"].rotation_mode = "XYZ"
arm.pose.bones["hand_l"].rotation_euler = (math.radians(25), 0.0, 0.0)
bpy.context.view_layer.update()
posed = evaluated(ring)
bone = arm.data.bones["ring_01_l"]
mw = np.array(arm.matrix_world)
skinning = mw @ np.array(pb.matrix) @ np.linalg.inv(np.array(bone.matrix_local)) @ np.linalg.inv(mw)
expect = rest @ skinning[:3, :3].T + skinning[:3, 3]
err = float(np.abs(posed - expect).max()) * MM
moved = float(np.linalg.norm(posed - rest, axis=1).max()) * MM
pairs = np.random.default_rng(0).integers(0, len(rest), (200, 2))
stretch = float(np.abs(np.linalg.norm(posed[pairs[:, 0]] - posed[pairs[:, 1]], axis=1)
                       - np.linalg.norm(rest[pairs[:, 0]] - rest[pairs[:, 1]], axis=1)).max()) * MM
check("posed, the ring turns with ring_01_l as one piece and never stretches",
      moved > 5.0 and err < 1e-3 and stretch < 1e-3, f"moved {moved:.1f} mm, off {err:.5f} mm, stretch {stretch:.5f} mm")
for name in ("ring_01_l", "hand_l"):
    arm.pose.bones[name].rotation_euler = (0.0, 0.0, 0.0)
bpy.context.view_layer.update()

# Turn
before = stone_dir(ring, shape)
r = fit([ring], side="L", finger="RING", segment="BASE", slide=0.5, gap_mm=GAP, turn=math.radians(90))
turned_shape = shape_in_world(ring)
after = stone_dir(ring, turned_shape)
check("Turn puts the stone a quarter round the finger, the ring where it was", r == {"FINISHED"}
      and abs(float(before @ after)) < 0.02 and np.linalg.norm(turned_shape.centre - shape.centre) * MM < 0.05,
      (float(before @ after), np.linalg.norm(turned_shape.centre - shape.centre) * MM))

# ------------------------------------------------------------------------------- refusals change nothing

loose = ring_mesh("Loose")
keep = (np.array(loose.matrix_world), len(loose.vertex_groups), loose.parent)


def unchanged(obj):
    return (np.allclose(np.array(obj.matrix_world), keep[0]) and (len(obj.vertex_groups), obj.parent) == keep[1:]
            and not obj.modifiers and rings._link(obj) is None)


r = fit([loose], side="L", finger="THUMB", segment="MIDDLE")
check("the thumb's middle is refused, and the ring is left as it was", r == {"CANCELLED"}
      and unchanged(loose), last[0])
bpy.ops.mesh.primitive_cube_add(size=0.02, location=(0.5, 0.5, 1.0))
cube = bpy.context.active_object
r = fit([loose, cube], side="L", finger="INDEX", segment="BASE")
check("a mesh without a hole is refused, and nothing is changed", r == {"CANCELLED"} and not cube.vertex_groups
      and "no hole" in last[0] and unchanged(loose), last[0])
bpy.data.objects.remove(cube)

# ------------------------------------------------------------------------------- three rings, the thumb

stack = [ring_mesh(f"Stack{i}", stone=False, minor=0.12 + 0.04 * i) for i in range(3)]
r = fit(stack, side="R", finger="MIDDLE", segment="BASE", slide=0.6, gap_mm=GAP, spacing_mm=0.5)
a, b = joint("middle_01_r"), joint("middle_02_r")
axis = (b - a) / np.linalg.norm(b - a)
spans = []
for o in stack:
    along = (world(o) - a) @ axis
    spans.append((float(along.min()), float(along.max())))
apart = [(spans[i + 1][0] - spans[i][1]) * MM for i in range(2)]
check("three rings go side by side on the right middle finger, 0.5 mm apart, in name order",
      r == {"FINISHED"} and all(abs(x - 0.5) < 0.02 for x in apart), (r, np.round(apart, 3)))
check("each is weighted fully to its joint", all(groups(o)[0] in ({"middle_01_r": 1.0}, {"middle_02_r": 1.0})
                                                 for o in stack), [groups(o)[0] for o in stack])
check("they were fitted together", len({rings._link(o)["stack"] for o in stack}) == 1
      and [rings._link(o)["order"] for o in stack] == [0, 1, 2])
thumb = ring_mesh("Thumb")
r = fit([thumb], side="R", finger="THUMB", segment="TIP", slide=0.3, gap_mm=GAP)
c = clearance_mm(world(thumb))
check("the tip of the right thumb takes a ring, clear of the skin", r == {"FINISHED"} and c.min() > 0.0
      and groups(thumb)[0] == {"thumb_03_r": 1.0}, (r, round(float(c.min()), 3)))

# ------------------------------------------------------------------------------- Refit

finger_shape = shape_in_world(ring)
fa, fb = joint("ring_01_l"), joint("ring_02_l")
fax = (fb - fa) / np.linalg.norm(fb - fa)
co = MIO.positions(body.data, np.float64)
m = np.array(body.matrix_world, np.float64)
wco = co @ m[:3, :3].T + m[:3, 3]
rel = wco - finger_shape.centre
along = rel @ fax
radial = rel - np.outer(along, fax)
dist = np.linalg.norm(radial, axis=1)
near = (np.abs(along) < 0.012) & (dist < 0.0125)                 # the ring finger around the ring
grown = wco + np.where(near[:, None], radial / np.maximum(dist, 1e-12)[:, None] * 0.001, 0.0)
MIO.set_positions(body.data, (grown - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T)
body.data.update()
select(ring)
r = run(bpy.ops.mfb.refit_rings)
new_shape = shape_in_world(ring)
grow = (new_shape.inner - finger_shape.inner) * MM
check("after the finger grows 1 mm all round, Refit makes the ring's inside 1 mm larger", r == {"FINISHED"}
      and 0.8 < grow < 1.2, f"{grow:.3f} mm")
check("Refit keeps the turn the ring was fitted with",
      abs(float(stone_dir(ring, new_shape) @ stone_dir(ring, finger_shape))) > 0.99)
before = {o.name: o.matrix_world.copy() for o in stack + [thumb]}
MIO.set_positions(body.data, co)
body.data.update()
select(arm)
r = run(bpy.ops.mfb.refit_rings)
check("with the rig selected, Refit refits all its rings", r == {"FINISHED"}
      and abs((shape_in_world(ring).inner - finger_shape.inner) * MM) < 0.05, r)
check("rings whose fingers didn't change stay where they were",
      all(np.allclose(np.array(before[o.name]), np.array(o.matrix_world), atol=1e-6) for o in stack + [thumb]))
select(loose)
check("Refit on a ring that wasn't fitted is refused", run(bpy.ops.mfb.refit_rings) == {"CANCELLED"}, last[0])

# ------------------------------------------------------------------------------- a low-poly ring

hexagon = ring_mesh("Hexagon", stone=False, n=6, k=4)
r = fit([hexagon], side="L", finger="INDEX", segment="BASE", gap_mm=GAP)
c = clearance_mm(world(hexagon))
check("a ring of six flat sides is fitted too, clear of the skin", r == {"FINISHED"} and c.min() > 0.0
      and groups(hexagon)[0] == {"index_01_l": 1.0}, (r, round(float(c.min()), 3), last[0]))

# ------------------------------------------------------------------------------- Bind to Body, Apply Body

select(arm)
r = run(bpy.ops.mfb.make_nails, armature=arm.name, digits="FINGERS")
nails = nail_maker.nails_of(arm, "FINGERS")
sleeve = shirt(arm, "Sleeve")
had = {o.name: groups(o) for o in (ring, nails)}
heard = []


def bind_to_body(*objs):
    heard.clear()
    me = SimpleNamespace(report=lambda level, text: heard.append(text), armature=arm.name, from_head=False, hair="NONE",
                         hair_group="", band_start=0.0, band_end=0.1, max_influences=0, hide_body=False)
    with bpy.context.temp_override(selected_objects=list(objs), active_object=arm):
        return bind.MFB_OT_bind_to_body.execute(me, bpy.context)


r = bind_to_body(ring, nails, sleeve)
check("Bind to Body binds the clothes and leaves the fitted ring and the made nails as they are, saying so",
      r == {"FINISHED"} and {o.name: groups(o) for o in (ring, nails)} == had and "Bound 1 mesh " in heard[0]
      and f"{ring.name} was left as it is" in heard[0] and "Refit" in heard[0] and "Make Nails" in heard[0], heard)
r = bind_to_body(ring)
check("... with only a ring selected, it changes nothing and names Refit", r == {"CANCELLED"} and "Refit" in heard[0]
      and groups(ring) == had[ring.name], heard)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(out) / "rings.blend"))          # working copies go next to it
co = MIO.positions(body.data, np.float64)
high = co[:, 2] < np.quantile(co[:, 2], 0.2)
MIO.set_positions(body.data, co + np.where(high[:, None], [0.002, 0.0, 0.0], 0.0))
body.data.update()
heard.clear()
select(arm)
r = body_ui.apply_body(SimpleNamespace(report=lambda level, text: heard.append(text)), bpy.context, arm)
line = {k: next((t for t in heard if t.startswith(k)), "") for k in ("What is bound", "Rings", "Nails")}
check("after Apply Body: Refit for the rings, Make Nails for the nails, Bind to Body for the clothes alone",
      r == {"FINISHED"} and "Refit" in line["Rings"] and "Stack0" in line["Rings"]
      and "Make Nails" in line["Nails"] and nails.name in line["Nails"]
      and "Sleeve" in line["What is bound"] and ring.name not in line["What is bound"]
      and nails.name not in line["What is bound"], heard)

# ------------------------------------------------------------------------------- export, panel

meshes, _ = export_ue.export_meshes(arm, scene)
check("Export to Unreal writes the rings with the character", all(o in meshes for o in [ring, thumb] + stack))


class Layout:
    """Records what a panel draws."""

    def __init__(self, seen):
        self.seen, self.enabled = seen, True

    def __getattr__(self, name):
        def call(*args, **kw):
            self.seen += [(name, a) for a in args[:1] + (kw.get("text", ""),)]
            return Layout(self.seen)
        return call


seen = []
select(ring, active=ring)
rings.MFB_PT_rings.draw(type("P", (), {"layout": Layout(seen)})(), bpy.context)
texts = [t for _, t in seen if isinstance(t, str)]
check("the panel offers Fit Ring and Refit, and names the active ring's joint",
      "mfb.fit_ring" in texts and "mfb.refit_rings" in texts
      and any("Wedding: on ring_01_l" in x for x in texts), texts)

# ------------------------------------------------------------------------------- Refit to Character

other = assemble(AssembleOptions(body_dna=scan.body, name="S", blend_shapes=False, materials=False,
                                 lods={0}))["armatures"]["body"]
other.location = (2.0, 0.0, 0.0)
bpy.context.view_layer.update()
kept = {o.name: (np.array(o.matrix_world), groups(o), dict(rings._link(o))) for o in [ring] + stack}
before = set(bpy.data.objects)
heard.clear()
me = SimpleNamespace(report=lambda level, text: heard.append(text), source=arm.name, target=other.name,
                     keep_weights=False, from_head=False, max_influences=0, rigid_group="", loose_mm=20.0,
                     smooth_mm=50.0)
with bpy.context.temp_override(selected_objects=[ring, nails, sleeve] + stack, active_object=ring):
    r = refit.MFB_OT_refit_to_character.execute(me, bpy.context)
bpy.context.view_layer.update()
made = {o.name: o for o in bpy.data.objects if o not in before}
copy = made.get("Wedding_S")
piled = [made.get(f"Stack{i}_S") for i in range(3)]
worn = made.get("Sleeve_S")
check("Refit to Character copies the fitted rings to the other character and leaves the made nails out, naming "
      "Make Nails", r == {"FINISHED"} and copy is not None and all(piled) and len(made) == 5 and heard
      and f"{nails.name} were left out" in heard[0] and "Make Nails" in heard[0], (sorted(made), heard))
check("... and the garment refit with them is bound to the other character with its body's weights, as before",
      worn is not None and worn.parent == other and len({k for w in groups(worn) for k in w}) > 20
      and "Sleeve_S" not in heard[0].split("fitted on")[-1] and "bound with S_body_rig's body weights" in heard[0],
      heard)
check("the rings themselves didn't change", all(
    np.allclose(np.array(o.matrix_world), kept[o.name][0], atol=1e-9) and (groups(o), dict(rings._link(o)))
    == kept[o.name][1:] and o.parent == arm for o in [ring] + stack))
if copy is not None and all(piled):
    link = rings._link(copy)
    mods = [m.object for m in copy.modifiers if m.type == "ARMATURE"]
    check("a ring's copy is the other character's: weighted fully to the same joint, on its rig, with a record of "
          "its own", all(w == {"ring_01_l": 1.0} for w in groups(copy)) and copy.parent == other and mods == [other]
          and link is not None and link["rig"] == other and link["finger"] == "RING" and link["side"] == "L",
          (sorted({k for w in groups(copy) for k in w})[:4], copy.parent.name, link and link["rig"].name))
    there = np.array(other.matrix_world @ other.data.bones["ring_01_l"].head_local)
    far = np.array(other.matrix_world @ other.data.bones["ring_02_l"].head_local)
    along = (far - there) / np.linalg.norm(far - there)
    centre = shape_in_world(copy).centre
    t = float((centre - there) @ along) / float(np.linalg.norm(far - there))
    off = float(np.linalg.norm(np.cross(centre - there, along))) * MM
    check("it sits on that character's ring finger, between its knuckles", 0.0 < t < 1.0 and off < 4.0,
          f"t={t:.2f}, {off:.1f} mm off")
    check("the rings fitted together are together there, in a stack of their own",
          len({rings._link(o)["stack"] for o in piled}) == 1 and [rings._link(o)["order"] for o in piled] == [0, 1, 2]
          and all(rings._link(o)["rig"] == other for o in piled)
          and rings._link(piled[0])["stack"] not in {rings._link(o)["stack"] for o in [ring] + stack}
          and rings._link(piled[0])["stack"] != link["stack"],
          [(o.name, rings._link(o)["stack"]) for o in piled + [copy, ring] + stack])
    rest = evaluated(copy)
    for name in ("ring_01_l", "ring_02_l"):
        other.pose.bones[name].rotation_mode = "XYZ"
        other.pose.bones[name].rotation_euler = (0.0, 0.0, math.radians(70))
    bpy.context.view_layer.update()
    posed = evaluated(copy)
    pairs = np.random.default_rng(0).integers(0, len(rest), (200, 2))
    stretch = float(np.abs(np.linalg.norm(posed[pairs[:, 0]] - posed[pairs[:, 1]], axis=1)
                           - np.linalg.norm(rest[pairs[:, 0]] - rest[pairs[:, 1]], axis=1)).max()) * MM
    moved = float(np.linalg.norm(posed - rest, axis=1).max()) * MM
    check("with that character's finger bent 70 degrees, the copy turns with it and keeps its shape",
          moved > 5.0 and stretch < 1e-3, f"moved {moved:.1f} mm, stretch {stretch:.5f} mm")
    for name in ("ring_01_l", "ring_02_l"):
        other.pose.bones[name].rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    stood = np.array(copy.matrix_world)
    select(arm)
    r = run(bpy.ops.mfb.refit_rings)
    bpy.context.view_layer.update()
    check("Refit Rings on the first character leaves the copies with the other one, and its own rings where they "
          "were", r == {"FINISHED"} and copy.parent == other and rings._link(copy)["rig"] == other
          and np.allclose(np.array(copy.matrix_world), stood, atol=1e-6)
          and all(np.allclose(np.array(o.matrix_world), kept[o.name][0], atol=1e-6) for o in [ring] + stack),
          (last[0], copy.parent.name, float(np.abs(np.array(ring.matrix_world) - kept[ring.name][0]).max())))

bpy.ops.wm.save_as_mainfile(filepath=str(Path(out) / "rings.blend"))
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

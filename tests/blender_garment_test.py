"""Headless test of Bind to Garment and Update (blender/garment.py).

blender -b --factory-startup --python tests/blender_garment_test.py [-- <ArchetypeDNA folder> <out folder>]

Without arguments, on a rig and a body made here (an arm bent at the elbow), so it needs no Epic data. Checks: a soft
piece's weights are the garment's at the nearest point, worked out again here triangle by triangle; weights that don't
add up and shape keys are read as the garment shows; Same Weights per Part; a button stays in place on the cloth with
the elbow bent; a belt and its buckle update in order; deleted garments, loops and every refusal leave the meshes
alone. With the arguments, the button on the sleeve again on Epic's archetype, its live rig running, then Export to
Unreal read back.
"""
import math
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import closest_point_on_tri

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, garment, rig  # noqa: E402
from mfb.blender.export_ue import export_meshes  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PROP = bind.PROP_GARMENT


def check(label, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# ---------------------------------------------------------------- helpers

def new_mesh(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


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


def along_x(name, x0, x1, radius, rings, sides=16):
    """An open tube along the arm."""
    verts = [(x0 + (x1 - x0) * r / (rings - 1), radius * math.cos(2 * math.pi * s / sides),
              1.4 + radius * math.sin(2 * math.pi * s / sides)) for r in range(rings) for s in range(sides)]
    faces = [(r * sides + s, r * sides + (s + 1) % sides, (r + 1) * sides + (s + 1) % sides, (r + 1) * sides + s)
             for r in range(rings - 1) for s in range(sides)]
    return new_mesh(name, verts, faces)


def box(at, size):
    """Vertices and faces of a box."""
    c = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    verts = np.asarray(at) + np.array(c) * np.asarray(size) / 2
    return verts.tolist(), [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def boxes(name, places, size=(0.01, 0.01, 0.004)):
    verts, faces = [], []
    for at in places:
        v, f = box(at, size)
        faces += [tuple(i + len(verts) for i in face) for face in f]
        verts += v
    return new_mesh(name, verts, faces)


def patch(name, x0, x1, y0, y1, z, n=5):
    """A flat grid, such as a pocket."""
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    return new_mesh(name, [(x, y, z) for x in xs for y in ys],
                    [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1)
                     for i in range(n - 1) for j in range(n - 1)])


def weights_of(obj):
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: g.weight for g in v.groups if g.weight > 0} for v in obj.data.vertices]


def same(a, b, tol=1e-6):
    return len(a) == len(b) and all(abs(x.get(k, 0.0) - y.get(k, 0.0)) <= tol for x, y in zip(a, b)
                                    for k in set(x) | set(y))


def rest(obj, co=None):
    m = np.array(obj.matrix_world)
    co = np.array([v.co for v in obj.data.vertices]) if co is None else co
    return co @ m[:3, :3].T + m[:3, 3]


def shown(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    co = np.array([v.co for v in me.vertices])
    ev.to_mesh_clear()
    return rest(ev, co)


def state(obj):
    """All that binding could change on a mesh object."""
    return (weights_of(obj), [g.name for g in obj.vertex_groups], obj.parent, obj.parent_type,
            [tuple(r) for r in obj.matrix_world], [tuple(r) for r in obj.matrix_parent_inverse],
            [(m.name, m.type, getattr(m, "object", None), getattr(m, "use_deform_preserve_volume", None),
              m.show_viewport, m.show_render) for m in obj.modifiers],
            [(k, str(dict(obj[k].items())) if hasattr(obj[k], "items") else obj[k]) for k in obj.keys()])


report = [""]


def run(op, active, others=(), **kw):
    """Run an operator with `active` and `others` selected; its report is in `report`."""
    report[0] = ""
    out = StringIO()
    with bpy.context.temp_override(selected_objects=[*others, active], active_object=active, object=active):
        try:
            with redirect_stdout(out):
                result = op(**kw)
        except RuntimeError as e:
            report[0] = str(e).strip()
            return {"CANCELLED"}
    report[0] = out.getvalue().strip()
    return result


def to_body(obj):
    return run(bpy.ops.mfb.bind_to_body, obj, armature=arm.name)


def to_garment(pieces, on, **kw):
    return run(bpy.ops.mfb.bind_to_garment, on, pieces, **kw)


def update(*objs):
    return run(bpy.ops.mfb.update_pieces, objs[-1], objs[:-1])


def afresh(op, pieces, *a, **kw):
    """Take every weight off the pieces, run the operation, and tell whether it finished and weighted every vertex:
    weights left from before can't pass for new ones."""
    for piece in pieces:
        piece.vertex_groups.clear()
    return op(*a, **kw) == {"FINISHED"} and all(weights_of(piece) and all(weights_of(piece)) for piece in pieces)


def bound(pieces, on, **kw):
    """Bind the pieces afresh."""
    return afresh(to_garment, pieces, pieces, on, **kw)


def refused(label, why, pieces, on, watch=()):
    objs = [*pieces, on, *watch]
    bpy.context.view_layer.update()
    before = [state(o) for o in objs]
    result = to_garment(pieces, on)
    check(f"refused, nothing changed: {label}", result == {"CANCELLED"} and why in report[0]
          and [state(o) for o in objs] == before, report[0])


def expected(points, on, on_points, cap=bind.DEFAULT_INFLUENCES):
    """The garment's weights at the nearest point to each point, triangle by triangle: an independent reading."""
    bones = {b.name for b in next(m.object for m in on.modifiers if m.type == "ARMATURE").data.bones if b.use_deform}
    src = []
    for w in weights_of(on):
        w = {k: v for k, v in w.items() if k in bones}
        total = sum(w.values())
        src.append({k: v / total for k, v in w.items()} if total > 1e-4 else {})
    on.data.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in on.data.loop_triangles]
    pts = [Vector(p) for p in on_points]
    out = []
    for p in map(Vector, points):
        hits = [closest_point_on_tri(p, *(pts[i] for i in t)) for t in tris]
        best = min(range(len(tris)), key=lambda i: (hits[i] - p).length_squared)
        a, b, c = (np.array(pts[i]) for i in tris[best])
        uv = np.linalg.lstsq(np.stack([b - a, c - a], axis=1), np.array(hits[best]) - a, rcond=None)[0]
        mix = {}
        for i, share in zip(tris[best], (1 - uv.sum(), *uv)):
            for k, v in src[i].items():
                mix[k] = mix.get(k, 0.0) + share * v
        top = dict(sorted(mix.items(), key=lambda kv: -kv[1])[:cap])
        out.append({k: v / sum(top.values()) for k, v in top.items()})
    return out


def affine(before, after):
    """The affine map that takes `before` to `after`, and its largest error."""
    h = np.c_[before, np.ones(len(before))]
    m = np.linalg.lstsq(h, after, rcond=None)[0]
    return m, float(np.abs(h @ m - after).max())


def bend(name, degrees):
    pb = arm.pose.bones[name]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0, 0, math.radians(degrees))
    bpy.context.view_layer.update()


def fade(obj, x0, x1):
    """Paint the cloth: upperarm turns into lowerarm from x0 to x1."""
    x = np.array([v.co.x for v in obj.data.vertices])
    low = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
    paint(obj, {"upperarm": 1 - low, "lowerarm": low, "spine": 0.0, "hand": 0.0})


def sleeve(name):
    obj = along_x(name, 0.22, 0.78, 0.06, 29)
    assert to_body(obj) == {"FINISHED"}, report[0]
    fade(obj, 0.3, 0.7)
    return obj


# ---------------------------------------------------------------- a character made here: an arm along X

reset_scene()
mfb.register()
rig_data = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Rig", rig_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
last = None
for bone, x0, x1 in (("spine", 0.0, 0.2), ("upperarm", 0.2, 0.5), ("lowerarm", 0.5, 0.8), ("hand", 0.8, 0.9)):
    eb = rig_data.edit_bones.new(bone)
    eb.head, eb.tail, eb.parent = (x0, 0, 1.4), (x1, 0, 1.4), last
    last = eb
helper = rig_data.edit_bones.new("helper")                   # a bone that doesn't deform
helper.head, helper.tail = (0.5, 0, 1.4), (0.5, 0, 1.5)
bpy.ops.object.mode_set(mode="OBJECT")
rig_data.bones["helper"].use_deform = False
arm["mfb_role"] = "body"
body = along_x("body_lod0_mesh", 0.0, 0.9, 0.05, 37)
x = np.array([v.co.x for v in body.data.vertices])
paint(body, {"spine": x < 0.2, "upperarm": (x >= 0.2) & (x < 0.5), "lowerarm": (x >= 0.5) & (x < 0.8), "hand": x >= 0.8})
body["mfb_role"], body["mfb_mesh_index"] = "body", 0
body.parent = arm
body.modifiers.new("Armature", "ARMATURE").object = arm
bpy.context.view_layer.update()
check("the rig made here counts as a character", bind.character_mesh(arm, "body") == body
      and bind.body_rigs(bpy.context.scene) == [arm])
TOP = 1.4 + 0.06                                             # the top of the sleeve
shirt = sleeve("Sleeve")

# --- a soft piece: each vertex takes the garment's weights at its nearest point
pocket = patch("Pocket", 0.40, 0.52, -0.03, 0.03, TOP + 0.002)
check("bind a pocket, each vertex on its own", bound([pocket], shirt, same_per_part=False), report[0])
want = expected(rest(pocket), shirt, rest(shirt))
got = weights_of(pocket)
check("its weights are the garment's at the nearest points", same(got, want, 1e-5) and len({str(w) for w in got}) >= 5)
check("they sum to 1", np.allclose([sum(w.values()) for w in got], 1.0, atol=1e-6))
check("it is parented to the rig, with an Armature modifier on it", pocket.parent == arm
      and [(m.type, m.object) for m in pocket.modifiers] == [("ARMATURE", arm)] and pocket.get(rig.PROP_BOUND) is True)
check("it remembers the garment and the options", garment.garment_of(pocket) == shirt
      and pocket[PROP]["same_per_part"] is False and pocket[PROP]["influences"] == 0)
check("Influences per Vertex 1", bound([pocket], shirt, same_per_part=False, max_influences=1)
      and all(len(w) == 1 for w in weights_of(pocket)) and pocket[PROP]["influences"] == 1)
check("bound again with the body's limit, the weights are back",
      bound([pocket], shirt, same_per_part=False, max_influences=0) and same(weights_of(pocket), want, 1e-5))

# --- garment weights that don't add up are read as Blender applies them
near = int(np.argmin(np.linalg.norm(rest(shirt) - np.array([0.44, 0.0, TOP]), axis=1)))
kept = weights_of(shirt)[near]
for bone, w in kept.items():
    shirt.vertex_groups[bone].add([near], w * 0.1, "REPLACE")
check("one garment vertex's weights multiplied by 0.1 change nothing",
      bound([pocket], shirt, same_per_part=False) and same(weights_of(pocket), got, 1e-6))
shirt.vertex_groups.new(name="helper").add([near], 1.0, "REPLACE")
check("weight on a bone that doesn't deform is ignored, as the Armature modifier does",
      bound([pocket], shirt, same_per_part=False) and same(weights_of(pocket), got, 1e-6))
shirt.vertex_groups.remove(shirt.vertex_groups["helper"])
for bone, w in kept.items():
    shirt.vertex_groups[bone].add([near], w, "REPLACE")

# --- Same Weights per Part
buttons = boxes("Buttons", [(0.40, 0, TOP + 0.003), (0.60, 0, TOP + 0.003)])
check("bind two buttons in one mesh", bound([buttons], shirt, same_per_part=True), report[0])
bw = weights_of(buttons)
check("every vertex of a button has the same weights",
      all(w == bw[0] for w in bw[:8]) and all(w == bw[8] for w in bw[8:]))
check("each button has its own", same(bw[:1], expected([(0.40, 0, TOP + 0.003)], shirt, rest(shirt)), 1e-5)
      and same(bw[8:9], expected([(0.60, 0, TOP + 0.003)], shirt, rest(shirt)), 1e-5) and not same(bw[:1], bw[8:9]),
      f"{bw[0]} / {bw[8]}")
v, f = box((0.45, 0, TOP + 0.003), (0.05, 0.01, 0.004))      # each face with vertices of its own, as imports can be
torn = new_mesh("Torn", [v[i] for face in f for i in face], [tuple(range(4 * i, 4 * i + 4)) for i in range(6)])
check("a button whose faces are split apart is still one part", bound([torn], shirt, same_per_part=True)
      and same(weights_of(torn), expected([(0.45, 0, TOP + 0.003)], shirt, rest(shirt)) * 24, 1e-5))
bpy.data.objects.remove(torn)

# --- the elbow bent 90 degrees: a button on cloth of uniform weights stays in its place on it
mixed = sleeve("Mixed")
x = rest(mixed)[:, 0]
flat = (x > 0.42) & (x < 0.56)
paint(mixed, {"upperarm": np.where(flat, 0.5, x < 0.5), "lowerarm": np.where(flat, 0.5, x >= 0.5)})
on_cloth, on_body = (boxes(n, [(0.47, 0, TOP + 0.003)]) for n in ("OnCloth", "OnBody"))
check("bind one button to the cloth, the same one to the body", bound([on_cloth], mixed, same_per_part=True)
      and afresh(to_body, [on_body], on_body), report[0])
cloth_rest, button_rest = shown(mixed), shown(on_cloth)
bend("lowerarm", 90)
m, fit = affine(cloth_rest[flat], shown(mixed)[flat])
place = np.c_[button_rest, np.ones(8)] @ m
off = [float(np.linalg.norm(shown(o) - place, axis=1).max()) * 1000 for o in (on_cloth, on_body)]
check("elbow bent 90 degrees, the button stays within 0.1 mm of its place on the cloth", fit < 1e-5 and off[0] < 0.1,
      f"{off[0]:.4f} mm")
check("bound to the body instead, it doesn't", off[1] > 1.0, f"{off[1]:.1f} mm")
bend("lowerarm", 0)

# --- a piece that already has an Armature modifier, with Preserve Volume
loop = patch("Loop", 0.44, 0.50, -0.02, 0.02, TOP + 0.002)
old = loop.modifiers.new("Mine", "ARMATURE")
old.use_deform_preserve_volume = True
check("Preserve Volume is turned off on the piece's own modifier", bound([loop], mixed, same_per_part=False)
      and list(loop.modifiers) == [old] and old.object == arm and not old.use_deform_preserve_volume)
loop_rest = shown(loop)
bend("lowerarm", 90)
off = np.linalg.norm(shown(loop) - np.c_[loop_rest, np.ones(len(loop_rest))] @ m, axis=1).max() * 1000
check("and it moves with the garment", off < 0.1, f"{off:.4f} mm")
bend("lowerarm", 0)

# --- a garment fitted with a shape key is read where the key puts it
keyed = sleeve("Keyed")
keyed.shape_key_add(name="Basis")
slide = keyed.shape_key_add(name="Slide")
for kp in slide.data:
    kp.co.x += 0.1
slide.value = 0.0
tag = patch("Tag", 0.48, 0.54, -0.02, 0.02, TOP + 0.002)
check("bind a tag to a garment with a shape key at 0", bound([tag], keyed, same_per_part=False), report[0])
at_rest = weights_of(tag)
slide.value = 1.0
check("a garment fitted with a shape key is read where the key puts it",
      bound([tag], keyed, same_per_part=False)
      and same(weights_of(tag), expected(rest(tag), keyed, rest(keyed) + np.array([0.1, 0, 0])), 1e-5)
      and max(abs(a.get("upperarm", 0) - b.get("upperarm", 0)) for a, b in zip(weights_of(tag), at_rest)) > 0.1)

# a key that turns a square into a dart: the diagonal that splits it changes, and with it the corners under a point
dart = new_mesh("Dart", [(0.4, 0, 1.5), (0.6, 0, 1.5), (0.6, 0.2, 1.5), (0.4, 0.2, 1.5)], [(0, 1, 2, 3)])
assert to_body(dart) == {"FINISHED"}, report[0]
paint(dart, {"spine": [1, 0, 0, 0], "upperarm": [0, 1, 0, 0], "lowerarm": [0, 0, 1, 0], "hand": [0, 0, 0, 1]})
dart.shape_key_add(name="Basis")
notch = dart.shape_key_add(name="Notch")
notch.data[1].co = (0.45, 0.15, 1.5)                         # (0.25, 0.75) of the square: inside its own diagonal
notch.value = 1.0
try:
    bind._triangles(dart, np.zeros(4))                       # too few positions: Blender refuses them
    failed = False
except RuntimeError:
    failed = True
check("a failed read leaves no temporary mesh",
      failed and [m.name for m in bpy.data.meshes if "Dart" in m.name] == ["Dart"])
blocks = (len(bpy.data.meshes), len(bpy.data.shape_keys))
dot = boxes("Dot", [(0.45, 0.16, 1.5)], (0.002, 0.002, 0.002))
blocks = (blocks[0] + 1, blocks[1])
check("a key that bends a face: the corners under the point are those of the face as it shows",
      bound([dot], dart, same_per_part=True)
      and same(weights_of(dot)[:1], [{"upperarm": 0.8, "lowerarm": 0.05, "hand": 0.15}], 1e-4), str(weights_of(dot)[0]))
check("and reading it leaves no mesh or shape key behind", (len(bpy.data.meshes), len(bpy.data.shape_keys)) == blocks)
for o in (dart, dot):
    bpy.data.objects.remove(o)

# --- where the piece stands: moved, turned and scaled, and a child of the garment before
badge = patch("Badge", -0.02, 0.02, -0.02, 0.02, 0.0)
badge.parent = shirt
badge.matrix_world = Matrix.LocRotScale(Vector((0.5, 0, TOP + 0.002)), Matrix.Rotation(0.6, 3, "Z"), Vector((1, 2, 1)))
bpy.context.view_layer.update()
before = rest(badge)
done = bound([badge], shirt, same_per_part=False)
bpy.context.view_layer.update()
check("a turned and scaled piece, child of the garment, keeps its place and takes the weights there",
      done and badge.parent == arm and np.abs(shown(badge) - before).max() < 1e-6
      and same(weights_of(badge), expected(before, shirt, rest(shirt)), 1e-5))

# --- Update: every piece keeps its options, the buckle follows the belt's new weights
belt = along_x("Belt", 0.45, 0.55, 0.063, 9)
buckle = boxes("A buckle", [(0.5, 0, TOP + 0.008)])
check("a piece can be the garment of another", bound([belt], shirt, same_per_part=False, max_influences=1)
      and bound([buckle], belt, same_per_part=True, max_influences=0)
      and garment.garment_of(buckle) == belt and garment.garment_of(belt) == shirt)
earlier = weights_of(buckle)
fade(shirt, 0.25, 0.64)                                      # the cloth's weights are painted again
check("Update with the garment selected", update(shirt) == {"FINISHED"}, report[0])
check("it updates every piece of the garment, and the pieces on them", "Updated 5 pieces" in report[0], report[0])
check("the pocket: each vertex on its own", same(weights_of(pocket), expected(rest(pocket), shirt, rest(shirt)), 1e-5))
bw = weights_of(buttons)
check("the buttons: the same weights per part", all(w == bw[0] for w in bw[:8]) and all(w == bw[8] for w in bw[8:])
      and same(bw[8:9], expected([(0.60, 0, TOP + 0.003)], shirt, rest(shirt)), 1e-5))
check("the belt: still 1 influence, from the new weights", all(len(w) == 1 for w in weights_of(belt))
      and same(weights_of(belt), expected(rest(belt), shirt, rest(shirt), 1), 1e-5))
check("the buckle: the belt's new weights", same(weights_of(buckle)[:1],
                                                 expected([(0.5, 0, TOP + 0.008)], belt, rest(belt)), 1e-5)
      and not same(weights_of(buckle), earlier, 1e-3), f"{earlier[0]} -> {weights_of(buckle)[0]}")
links = [dict(o[PROP].items()) for o in (pocket, buttons, belt, buckle)]
check("the options stay", [(k["same_per_part"], k["influences"]) for k in links]
      == [(False, 0), (True, 0), (False, 1), (True, 0)], str(links))
before = [state(o) for o in (pocket, buttons, belt, buckle)]
check("updated on its own afterwards, the buckle gets the very same weights",
      afresh(update, [buckle], buckle)
      and [weights_of(o) for o in (pocket, buttons, belt, buckle)] == [s[0] for s in before])
fade(shirt, 0.3, 0.7)
check("Update with one piece selected changes that piece only", update(pocket) == {"FINISHED"}
      and "Updated 1 piece " in report[0] and not same(weights_of(pocket), before[0][0], 1e-3)
      and [weights_of(o) for o in (buttons, belt, buckle)] == [s[0] for s in before[1:]], report[0])
paint(belt, {"upperarm": 0.0, "lowerarm": 0.0, "hand": 1.0})
check("with the buckle selected, a belt painted by hand is left alone", update(buckle) == {"FINISHED"}
      and weights_of(buckle) == [{"hand": 1.0}] * 8 and weights_of(belt)[0] == {"hand": 1.0})
check("with the belt selected, the belt and its buckle", update(belt) == {"FINISHED"}
      and "Updated 2 pieces" in report[0] and not any("hand" in w for w in weights_of(belt) + weights_of(buckle)))
check("Update with neither a piece nor a garment", update(body) == {"CANCELLED"} and "Select pieces" in report[0],
      report[0])

# --- duplicates, a saved file
for o in bpy.context.view_layer.objects:
    o.select_set(o in (shirt, pocket))
bpy.context.view_layer.objects.active = shirt
bpy.ops.object.duplicate()
check("a piece duplicated with its garment follows the copy",
      garment.garment_of(bpy.data.objects["Pocket.001"]) == bpy.data.objects["Sleeve.001"]
      and garment.garment_of(pocket) == shirt)
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "garment.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
arm, body, shirt, shirt2, pocket, pocket2, buttons, belt, buckle, keyed, tag = (
    bpy.data.objects[n] for n in ("Rig", "body_lod0_mesh", "Sleeve", "Sleeve.001", "Pocket", "Pocket.001", "Buttons",
                                  "Belt", "A buckle", "Keyed", "Tag"))
fade(shirt, 0.25, 0.64)
check("saved and opened again, Update still finds the pieces", update(shirt) == {"FINISHED"}
      and "Updated 5 pieces" in report[0]
      and same(weights_of(pocket), expected(rest(pocket), shirt, rest(shirt)), 1e-5), report[0])
fade(shirt, 0.3, 0.7)
update(shirt)

# --- out of the view layer, an object has no placement to read (none at all once the file is opened again)
drawer = bpy.data.collections.new("Drawer")
bpy.context.scene.collection.children.link(drawer)
arm.location = (0.0, 0.0, 0.5)
for o in (pocket, shirt2):
    drawer.objects.link(o)
    bpy.context.scene.collection.objects.unlink(o)
bpy.context.view_layer.layer_collection.children["Drawer"].exclude = True
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "garment.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
arm, body, shirt, shirt2, pocket, pocket2, buttons, belt, buckle, keyed, tag = (
    bpy.data.objects[n] for n in ("Rig", "body_lod0_mesh", "Sleeve", "Sleeve.001", "Pocket", "Pocket.001", "Buttons",
                                  "Belt", "A buckle", "Keyed", "Tag"))
before = [state(o) for o in (pocket, pocket2)]
check("a piece in an excluded collection is named and left alone, the others are updated", update(shirt) == {"FINISHED"}
      and "Updated 4 pieces" in report[0] and "Pocket isn't in the view layer" in report[0]
      and state(pocket) == before[0], report[0])
check("a garment in an excluded collection: refused, nothing changed", update(pocket2) == {"CANCELLED"}
      and "Sleeve.001 isn't in the view layer" in report[0] and state(pocket2) == before[1], report[0])
bpy.context.view_layer.layer_collection.children["Drawer"].exclude = False
shirt.hide_viewport = True
check("a garment with Disable in Viewports: refused", update(buttons) == {"CANCELLED"}
      and "Sleeve isn't evaluated in the view layer" in report[0], report[0])
shirt.hide_viewport = False
bpy.context.view_layer.update()
check("shown again, all are updated where they stand, on a rig that moved", update(shirt) == {"FINISHED"}
      and "Updated 5 pieces" in report[0]
      and same(weights_of(pocket), expected(rest(pocket), shirt, rest(shirt)), 1e-5), report[0])
arm.location = (0.0, 0.0, 0.0)
bpy.context.view_layer.update()

# --- the garment deleted: skipped by name, the others updated
for o in bpy.context.view_layer.objects:
    o.select_set(o == shirt2)
bpy.context.view_layer.objects.active = shirt2
bpy.ops.object.delete()                                      # as in the interface
before = state(pocket2)
sent = export_meshes(arm, bpy.context.scene)[0]
check("a deleted garment that its piece keeps in the file isn't exported with the character; the piece is",
      shirt2.parent == arm and shirt2 not in sent and pocket2 in sent and shirt in sent and body in sent,
      str(sorted(o.name for o in sent)))
check("the garment deleted in the interface: its piece is named and left alone", garment.garment_of(pocket2) is None
      and update(pocket2) == {"CANCELLED"} and "Pocket.001's garment was deleted" in report[0]
      and state(pocket2) == before, report[0])
check("the other selected pieces are updated all the same", update(pocket2, pocket) == {"FINISHED"}
      and "Updated 1 piece " in report[0] and "Pocket.001's garment was deleted" in report[0], report[0])
bpy.data.objects.remove(keyed)
check("the same for one removed from the file", update(tag) == {"CANCELLED"}
      and "Tag's garment was deleted" in report[0], report[0])
check("such a piece can be bound to another garment", to_garment([tag], shirt) == {"FINISHED"}
      and garment.garment_of(tag) == shirt)

# --- loops
refused("a garment on its own piece", "A buckle follows Belt", [belt], buckle)
refused("on the piece of its piece", "A buckle follows Sleeve", [pocket, shirt], buckle, watch=[belt])
shirt[PROP] = {"garment": buckle, "same_per_part": True, "influences": 0}       # made by hand
before = [state(o) for o in (shirt, belt, buckle, pocket)]
check("Update refuses a loop made by hand, nothing changed", update(shirt) == {"CANCELLED"} and "loop" in report[0]
      and [state(o) for o in (shirt, belt, buckle, pocket)] == before, report[0])
check("and with only a piece that hangs from the loop selected", update(pocket) == {"CANCELLED"} and "loop" in report[0]
      and "Pocket" not in report[0] and state(pocket) == before[3], report[0])
good = patch("Good", 0.40, 0.46, -0.02, 0.02, TOP + 0.002)
refused("a new piece on a garment in a loop", "loop", [good], shirt)
del shirt[PROP]

# --- refusals: a good piece is selected along with the one at fault, and nothing changes on either
loose = along_x("Loose", 0.3, 0.6, 0.06, 5)
refused("a garment bound to nothing", "isn't bound to a character's rig", [good], loose)
refused("the character's body as the garment", "use Bind to Body", [good], body)
check("refused: nothing but the garment selected", to_garment([], shirt) == {"CANCELLED"}
      and "Select the pieces to bind to Sleeve" in report[0], report[0])
check("refused: the rig as the active object", to_garment([good], arm) == {"CANCELLED"}
      and "Select the pieces, then" in report[0], report[0])
sm = next(m for m in shirt.modifiers if m.type == "ARMATURE")
for label, why, attr, value, back in (
        ("Preserve Volume on the garment", "uses Preserve Volume", "use_deform_preserve_volume", True, False),
        ("envelopes", "uses Bone Envelopes", "use_bone_envelopes", True, False),
        ("vertex groups off", "Vertex Groups off", "use_vertex_groups", False, True),
        ("a modifier off in renders", "is off in renders", "show_render", False, True),
        ("a modifier off in the viewport", "is off in the viewport", "show_viewport", False, True),
        ("a multi-modifier", "uses Multi Modifier", "use_multi_modifier", True, False),
        ("a vertex group mask", "the vertex group upperarm as a mask", "vertex_group", "upperarm", "")):
    setattr(sm, attr, value)
    refused(label, why, [good], shirt)
    check(f"Update refuses it too: {label}", update(pocket) == {"CANCELLED"} and why in report[0])
    setattr(sm, attr, back)
other = bpy.data.objects.new("Other", bpy.data.armatures.new("Other"))
bpy.context.scene.collection.objects.link(other)
sm.object = other
refused("a garment on a rig that isn't a character's", "deforms it by Other", [good], shirt)
sm.object = arm
second = shirt.modifiers.new("Second", "ARMATURE")
refused("two Armature modifiers", "2 active Armature modifiers", [good], shirt)
shirt.modifiers.remove(second)
shirt.parent_type, shirt.parent_bone = "BONE", "hand"
refused("a garment parented to a bone too", "parented to Rig by Bone", [good], shirt)
shirt.parent_type = "OBJECT"
held = shirt.constraints.new("COPY_LOCATION")
refused("a garment moved by a constraint", "object constraints", [good], shirt)
shirt.constraints.remove(held)
mirror = shirt.modifiers.new("Mirror", "MIRROR")
refused("a garment with a live Mirror", "Mirror modifier", [good], shirt)
shirt.modifiers.remove(mirror)
good.modifiers.new("Armature", "ARMATURE")
for obj, label in ((shirt, "the garment"), (good, "the piece")):
    edit = obj.modifiers.new("Copied", "DATA_TRANSFER")
    edit.use_vert_data, edit.data_types_verts = True, {"VGROUP_WEIGHTS"}
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_move_to_index(modifier="Copied", index=0)
    refused(f"a Data Transfer modifier that changes {label}'s weights", "change its weights (Copied)", [good], shirt)
    edit.data_types_verts = {"BEVEL_WEIGHT_VERT"}
    check(f"one that copies something else on {label} is accepted", to_garment([good], shirt) == {"FINISHED"}, report[0])
    obj.modifiers.remove(edit)
to_body(good)
check("Bind to Body on a piece removes the link", PROP not in good and garment.garment_of(good) is None
      and update(good) == {"CANCELLED"} and "Select pieces" in report[0], report[0])
twin = bpy.data.objects.new("Twin", buttons.data)
bpy.context.scene.collection.objects.link(twin)
refused("a piece that shares its mesh", "shares its mesh", [good, twin], shirt, watch=[buttons])
bpy.context.scene.collection.objects.unlink(twin)            # kept in the file, in no scene
refused("a piece that shares its mesh with an object in no scene", "shares its mesh with Twin", [good, buttons], shirt,
        watch=[twin])
kept_weights = weights_of(twin)
check("Bind to Body refuses it too", to_body(buttons) == {"CANCELLED"} and "shares its mesh with Twin" in report[0]
      and weights_of(twin) == kept_weights, report[0])
bpy.data.objects.remove(twin)
keep = {g.name: np.array([next((e.weight for e in v.groups if e.group == g.index), 0.0) for v in shirt.data.vertices])
        for g in shirt.vertex_groups}
only = np.arange(len(shirt.data.vertices)) == near
paint(shirt, {"upperarm": np.where(only, 0.0, keep["upperarm"]), "lowerarm": np.where(only, 5e-5, keep["lowerarm"])})
far = patch("Far", 0.70, 0.74, -0.02, 0.02, TOP + 0.002)
over = patch("Over", 0.43, 0.45, -0.005, 0.005, TOP + 0.002)
refused("a garment without weight under a piece", "Sleeve has no weight", [far, over], shirt)
check("the vertex it names has none", f"(vertex {near})" in report[0], report[0])
check("away from there, the same garment binds", bound([far], shirt), report[0])
tri = np.array([(0.4123, 0.0117, 1.5371), (0.4391, 0.0031, 1.5403), (0.4207, 0.0313, 1.5297)])
scrap = new_mesh("Scrap", tri, [(0, 1, 2)])                  # one triangle, its first corner without weight
assert to_body(scrap) == {"FINISHED"}, report[0]
paint(scrap, {"spine": 0.0, "upperarm": [0, 1, 0], "lowerarm": [0, 0, 1]})
speck = boxes("Speck", [np.array([0.0008, 0.4996, 0.4996]) @ tri], (1e-3, 1e-3, 1e-3))
out_of_it = (tri[1] + tri[2]) / 2 - tri[0]
edge = boxes("Edge", [tri[1] + t * (tri[2] - tri[1]) + 0.1 * out_of_it for t in np.linspace(0.02, 0.98, 97)],
             (1e-5, 1e-5, 1e-5))
speck.parent = edge.parent = arm
there = []
for far_off in (0, 32, 1024):                                # the same wherever the character stands
    arm.location = (far_off, 0, 0)
    bpy.context.view_layer.update()
    refused(f"a point that takes 0.08% of its weights there, {far_off} m from the origin", "Scrap has no weight",
            [speck], scrap)
    check(f"points nearest the opposite edge take none, whatever the rounding, {far_off} m from the origin: bound",
          bound([edge], scrap, same_per_part=True), report[0])
    there.append(weights_of(edge))
check("with the same weights everywhere", same(there[1], there[0], 1e-5) and same(there[2], there[0], 1e-5))
arm.location = (0, 0, 0)
bpy.context.view_layer.update()
for o in (scrap, speck, edge):
    bpy.data.objects.remove(o)
paint(shirt, {"upperarm": keep["upperarm"], "lowerarm": keep["lowerarm"]})
wire = new_mesh("Wire", [(0.3, 0, 1.5), (0.4, 0, 1.5)], [])
to_body(wire)
refused("a garment without faces", "no faces", [good], wire)
check("a piece that can't be bound is named, the others are bound",
      to_garment([good, body], shirt) == {"FINISHED"} and "body_lod0_mesh is a mesh of a character" in report[0]
      and "Bound 1 piece " in report[0], report[0])

# ---------------------------------------------------------------- on Epic's archetype, with the live rig
if args:
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder
    folder, out = args[0], Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    reset_scene()
    scan = scan_folder(folder)
    arm = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="G", blend_shapes=False,
                                   materials=False))["armatures"]["body"]
    body = bind.character_mesh(arm, "body")
    elbow = np.array(arm.matrix_world @ arm.data.bones["lowerarm_l"].head_local)
    me = body.data.copy()                                    # a shirt: the body pushed out 8 mm
    shirt = bpy.data.objects.new("Shirt", me)
    bpy.context.scene.collection.objects.link(shirt)
    shirt.vertex_groups.clear()
    me.vertices.foreach_set("co", np.array([v.co + 0.008 * v.normal for v in me.vertices]).ravel())
    me.update()
    to_body(shirt)
    points = rest(shirt)
    around = np.linalg.norm(points - elbow, axis=1) < 0.09
    ids = np.flatnonzero(around).tolist()
    for vg in shirt.vertex_groups:
        vg.remove(ids)
    for name in ("upperarm_l", "lowerarm_l"):                # painted: even weights around the elbow
        (shirt.vertex_groups.get(name) or shirt.vertex_groups.new(name=name)).add(ids, 0.5, "REPLACE")
    at = int(np.flatnonzero(around)[np.argmax(points[around][:, 1])])            # the back of the elbow
    normal = np.array(shirt.data.vertices[at].normal)
    on_cloth, on_body = (boxes(n, [points[at] + 0.003 * normal], (0.01, 0.004, 0.01)) for n in ("Button", "OnBody"))
    check("archetype: bind a button to the shirt", to_garment([on_cloth], shirt, same_per_part=True) == {"FINISHED"},
          report[0])
    check("archetype: the influence limit is the body DNA's",
          garment._Garment(bpy.context, shirt).limit == bind.dna_influences(body) != bind.DEFAULT_INFLUENCES)
    to_body(on_body)
    cloth_rest, button_rest = shown(shirt), shown(on_cloth)
    bend("lowerarm_l", 90)
    flat = np.linalg.norm(points - elbow, axis=1) < 0.08
    m, fit = affine(cloth_rest[flat], shown(shirt)[flat])
    place = np.c_[button_rest, np.ones(8)] @ m
    off = [float(np.linalg.norm(shown(o) - place, axis=1).max()) * 1000 for o in (on_cloth, on_body)]
    check("archetype: elbow bent 90 degrees, the button stays within 0.1 mm of its place on the cloth",
          fit < 1e-4 and off[0] < 0.1, f"{off[0]:.4f} mm, cloth fit {fit * 1000:.4f} mm")
    check("archetype: bound to the body instead, it doesn't", off[1] > 1.0, f"{off[1]:.1f} mm")
    bend("lowerarm_l", 0)

    pieces = boxes("Pieces", [points[at] + 0.003 * normal, points[np.argmin(points[:, 2])] + [0, 0, -0.003]])
    to_garment([pieces], shirt, same_per_part=True)
    wanted = weights_of(pieces)
    with bpy.context.temp_override(selected_objects=[on_cloth, pieces]):
        done = bpy.ops.mfb.export_unreal(directory=str(out), selected_only=True, skeleton="BODY", dna=False,
                                         animation=False)
    fbx = out / f"{arm.name.removesuffix('_rig')}.fbx"
    reset_scene()
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    back = {o.name.split(".")[0]: o for o in bpy.data.objects if o.type == "MESH"}
    check("Export to Unreal, Selected Meshes Only: the pieces and nothing else, skinned", done == {"FINISHED"}
          and sorted(back) == ["Button", "Pieces"]
          and all(any(m.type == "ARMATURE" and m.object for m in o.modifiers) for o in back.values()), str(sorted(back)))
    check("with their weights", "Pieces" in back and same(weights_of(back["Pieces"]), wanted, 1e-4))

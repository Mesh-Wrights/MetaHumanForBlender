"""Headless test of Refit to Character (blender/refit.py).

blender -b --factory-startup --python tests/blender_refit_test.py [-- <ArchetypeDNA folder>]

Without arguments, on characters made here, so it needs no Epic data: a body of a torso and two legs, the same body
widened by 20 % (B), and B again in centimetres. Checks: A onto A moves nothing; a shirt 5 mm off A's torso is 5 mm off
B's, as the Penetration Report measures it, and its shape key moves with it; a skirt over both legs doesn't tear (and
does without smoothing); a shape key that moves nothing takes the Basis's result, and the progress reaches 1; a
garment far from A's skin gets a note; the same fit with both characters moved, turned and posed and B in centimetres,
and with B scaled unevenly (the copy keeps its shear); a rigid button keeps its shape; both weight modes, the copies
following B and not A, the garment left as it was; the weights of B's recorded LOD 0 body, placed by B's rig, with that
body disabled or renamed; a piece keeps following its garment's copy in both weight modes (bound to it again without
Keep Weights), or says why not; From and To offer only rigs; modifiers and drivers reading A's rig or body, or a
garment refit with it, read B's or its copy, also from a combined skeleton to split ones and back, and Single Property
drivers on A's rig or its armature; to a rig in centimetres, the modifiers' distances are in its units, those inside a
Cloth's and a Collision's settings too; the refusals (joints B lacks or doesn't deform with, with Keep Weights; a
modifier on or a driver not muted that reads another of A's objects, at any depth, a collection of them (a Boolean's, a
Cloth's collisions or forces, a Dynamic Paint surface's brushes), one of them inside a node tree, or a joint or a
property B lacks; a modifier bound to one; between units, a distance that a driver or keyframes set, nested ones too; a
body with its vertices in another order or without LOD 0; no weight under the garment; a garment parented to a joint,
under a game LOD preview, or of zero scale, and a rig of zero scale) make nothing, and a failure while the copies are
made leaves none. With the argument, on Epic's archetype: A onto A, then A's torso and arms pushed out 5 mm,
refit to the archetype widened by 20 % and assembled in centimetres.
"""
import math
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, garment, nail_maker, penetration, refit, rig  # noqa: E402
from mfb.blender.assemble import PROP_SKIN  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fails = 0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# ---------------------------------------------------------------- helpers

def new_mesh(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tube(centre, z0, z1, rx, ry, rings, sides):
    """Vertices and quads of an open tube along Z, with an elliptic section."""
    verts = [(centre[0] + rx * math.cos(2 * math.pi * s / sides), centre[1] + ry * math.sin(2 * math.pi * s / sides),
              z0 + (z1 - z0) * r / (rings - 1)) for r in range(rings) for s in range(sides)]
    faces = [(r * sides + s, r * sides + (s + 1) % sides, (r + 1) * sides + (s + 1) % sides, (r + 1) * sides + s)
             for r in range(rings - 1) for s in range(sides)]
    return verts, faces


def joined(*parts):
    verts, faces = [], []
    for v, f in parts:
        faces += [tuple(i + len(verts) for i in face) for face in f]
        verts += v
    return verts, faces


def paint(obj, groups):
    for name, weights in groups.items():
        vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        for i, w in enumerate(np.broadcast_to(weights, len(obj.data.vertices)).tolist()):
            if w > 0:
                vg.add([i], float(w), "REPLACE")


def weights_of(obj):
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: round(g.weight, 6) for g in v.groups if g.weight > 0} for v in obj.data.vertices]


def object_input(mod, socket, value=None):
    """A Geometry Nodes modifier's input (`properties.inputs` in Blender 5.2 and later, an ID property before): set
    to `value` if given, then read."""
    inputs = getattr(getattr(mod, "properties", None), "inputs", None)
    if inputs is not None:
        if value is not None:
            getattr(inputs, socket).value = value
        return getattr(inputs, socket).value
    if value is not None:
        mod[socket] = value
    return mod[socket]


def same_weights(a, b, tol=1e-5):
    return len(a) == len(b) and all(x.keys() == y.keys() and all(abs(x[k] - y[k]) <= tol for k in x)
                                    for x, y in zip(a, b))


def local(obj):
    return np.array([v.co for v in obj.data.vertices], np.float64)


def in_rig(obj, arm, co=None):
    """The object's vertices (its mesh's, or `co`) in the space of the armature `arm`."""
    m = np.array(arm.matrix_world.inverted() @ obj.matrix_world)
    co = local(obj) if co is None else co
    return co @ m[:3, :3].T + m[:3, 3]


def shown(obj):
    """World positions as the object shows (pose, modifiers)."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    co = np.array([v.co for v in me.vertices])
    ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def state(obj):
    """All that refitting could change on a garment."""
    return (local(obj).tobytes(), weights_of(obj), obj.parent, [tuple(r) for r in obj.matrix_world],
            [(m.name, m.type, getattr(m, "object", None)) for m in obj.modifiers], sorted(obj.keys()),
            [kb.name for kb in obj.data.shape_keys.key_blocks] if obj.data.shape_keys else [])


report = [""]


def run(op, selected, active=None, **kw):
    report[0] = ""
    out = StringIO()
    active = active or selected[-1]
    with bpy.context.temp_override(selected_objects=list(selected), active_object=active, object=active):
        try:
            with redirect_stdout(out):
                result = op(**kw)
        except RuntimeError as e:
            report[0] = str(e).strip()
            return {"CANCELLED"}
    report[0] = out.getvalue().strip()
    return result


def to_body(objs, arm):
    return run(bpy.ops.mfb.bind_to_body, objs, armature=arm.name)


def made_by(objs, src, dst, **kw):
    """Refit `objs` from `src` to `dst`: the copies made, or None when refused."""
    before = set(bpy.data.objects)
    result = run(bpy.ops.mfb.refit_to_character, objs, source=src.name, target=dst.name, **kw)
    new = [o for o in bpy.data.objects if o not in before]
    if result != {"FINISHED"}:
        return None
    return sorted(new, key=lambda o: o.name)


def refused(label, why, objs, src, dst, **kw):
    blocks = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys))
    states = [state(o) for o in objs]
    result = run(bpy.ops.mfb.refit_to_character, objs, source=src.name, target=dst.name, **kw)
    check(f"refused, nothing made: {label}", result == {"CANCELLED"} and why in report[0]
          and (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys)) == blocks
          and [state(o) for o in objs] == states, report[0])


def signed_mm(obj, arm):
    """The signed distance (mm) of each vertex of `obj`, as it shows, to the skin of `arm`, as the Penetration Report
    measures it; and which are ambiguous."""
    skins = penetration.skin_meshes(bpy.context, arm)
    for o in skins:
        o.hide_viewport = False
    bpy.context.view_layer.update()
    surface = penetration.SkinSurface(bpy.context, skins)
    co, _, _ = penetration.evaluated(bpy.context, obj)
    return surface.signed(co)


def around(ratios, edges, n):
    """Each edge's stretch over the median stretch of the edges that share a vertex with it."""
    touching = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges.tolist()):
        touching[a].append(i)
        touching[b].append(i)
    out = []
    for i, (a, b) in enumerate(edges.tolist()):
        others = [ratios[j] for j in set(touching[a] + touching[b]) if j != i]
        out.append(ratios[i] / np.median(others))
    return np.array(out)


def edge_ratios(old, new, edges, scale=1.0):
    return (np.linalg.norm(new[edges[:, 1]] - new[edges[:, 0]], axis=1)
            / (np.linalg.norm(old[edges[:, 1]] - old[edges[:, 0]], axis=1) * scale))


def edges_of(obj):
    return np.array([tuple(e.vertices) for e in obj.data.edges])


# ---------------------------------------------------------------- characters made here

BONES = (("pelvis", (0, 0, 0.9), (0, 0, 1.0), None), ("spine", (0, 0, 1.0), (0, 0, 1.5), "pelvis"),
         ("thigh_l", (0.1, 0, 0.9), (0.1, 0, 0.05), "pelvis"), ("thigh_r", (-0.1, 0, 0.9), (-0.1, 0, 0.05), "pelvis"))
BODY = joined(tube((0, 0), 0.9, 1.5, 0.15, 0.15, 25, 24), tube((0.1, 0), 0.05, 0.9, 0.07, 0.07, 35, 16),
              tube((-0.1, 0), 0.05, 0.9, 0.07, 0.07, 35, 16))
TORSO = 25 * 24                                              # the torso's vertices come first


def character(name, widen=1.0, scale=1.0, metres=True, order=None, lod=0):
    """A rig and its body: the body widened along X, everything multiplied by `scale` (with metres False, a rig in
    centimetres), its vertices in another `order` (new index -> old), its mesh named for `lod`."""
    data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for bone, head, tail, parent in BONES:
        eb = data.edit_bones.new(bone)
        eb.head, eb.tail = Vector(head) * scale, Vector(tail) * scale
        eb.parent = data.edit_bones[parent] if parent else None
    bpy.ops.object.mode_set(mode="OBJECT")
    arm["mfb_role"] = "body"
    arm["mfb_metres"], arm["mfb_units_version"] = metres, 2
    verts = np.array(BODY[0]) * [widen, 1.0, 1.0] * scale
    faces = BODY[1]
    if order is not None:
        where = np.argsort(order)                            # old index -> new
        verts, faces = verts[order], [tuple(int(where[i]) for i in f) for f in faces]
    body = new_mesh(f"{name}_body", verts, faces)
    body.data.name = f"body_lod{lod}_mesh"
    old = np.arange(len(verts)) if order is None else np.asarray(order)
    z, x = np.array(BODY[0])[old, 2], np.array(BODY[0])[old, 0]
    torso = old < TORSO
    paint(body, {"spine": torso & (z >= 1.0), "pelvis": torso & (z < 1.0), "thigh_l": ~torso & (x > 0),
                 "thigh_r": ~torso & (x < 0)})
    body["mfb_role"], body["mfb_mesh_index"] = "body", 0
    body.parent = arm
    body.modifiers.new("Armature", "ARMATURE").object = arm
    bpy.context.view_layer.update()
    return arm, body


def shirt_points(body, offset=0.005):
    """A's torso pushed out along its normals, between the hips and the chest: points and quads."""
    co = local(body)[:TORSO].reshape(25, 24, 3)[3:20]
    n = co.copy()
    n[..., 2] = 0.0
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    verts = (co + offset * n).reshape(-1, 3)
    faces = [(r * 24 + s, r * 24 + (s + 1) % 24, (r + 1) * 24 + (s + 1) % 24, (r + 1) * 24 + s)
             for r in range(16) for s in range(24)]
    return verts, faces


reset_scene()
mfb.register()
scene = bpy.context.scene
A, bodyA = character("Ada_rig")
Bw, bodyB = character("Bea_rig", widen=1.2)
check("both characters made here count as characters", bind.body_rigs(scene) == [A, Bw]
      and penetration.skin_meshes(bpy.context, Bw) == [bodyB])

shirt = new_mesh("Shirt", *shirt_points(bodyA))
skirt = new_mesh("Skirt", *tube((0, 0), 0.85, 0.45, 0.26, 0.11, 17, 48))
check("bind the shirt and the skirt to A", to_body([shirt, skirt], A) == {"FINISHED"}, report[0])
kept = [state(o) for o in (shirt, skirt)]

# --- A onto A
copies = made_by([shirt], A, A)
check("A onto A: a copy is made", copies is not None and len(copies) == 1, report[0])
same = copies[0]
moved = np.abs(in_rig(same, A) - in_rig(shirt, A)).max() * 1000.0
check("A onto A: no vertex moves by more than 0.001 mm", moved < 1e-3, f"{moved:.2e} mm")
check("A onto A: the copy is named for the character and bound to it", same.name == "Shirt_Ada"
      and same.parent == A and [m.object for m in same.modifiers if m.type == "ARMATURE"] == [A])
bpy.data.objects.remove(same)

# --- the shirt onto B, widened by 20 %
check("the dialog picks From and To: the rig the garments are bound to, the other one",
      refit.source_rig(bind.body_rigs(scene), [shirt, skirt]) == A)
fields = {k: eval(v, vars(refit)) if isinstance(v, str) else v                  # noqa: S307 (postponed annotations)
          for k, v in refit.MFB_OT_refit_to_character.__annotations__.items()}
check("From and To offer the rigs with an assembled body, not every object of the scene",
      refit._rig_names(None, bpy.context, "") == ["Ada_rig", "Bea_rig"]
      and all(fields[k].keywords.get("search") is refit._rig_names for k in ("source", "target")))
on_a, amb_a = signed_mm(shirt, A)
copies = made_by([shirt], A, Bw)
check("refit the shirt to B", copies is not None, report[0])
fit = copies[0]
on_b, amb_b = signed_mm(fit, Bw)
check("the shirt was 5 mm off A's skin", abs(np.median(on_a) - 5.0) < 0.05 and not amb_a.any(),
      f"median {np.median(on_a):.3f} mm")
check("refit to B: the median signed distance is 5 mm +- 0.5 mm above B's skin", abs(np.median(on_b) - 5.0) < 0.5
      and not amb_b.any(), f"median {np.median(on_b):.3f} mm, {on_b.min():.3f} to {on_b.max():.3f}")
check("refit to B: no vertex under the skin, none further than 6 mm", on_b.min() > 0.0 and on_b.max() < 6.0,
      f"{on_b.min():.3f} to {on_b.max():.3f} mm")
check("the report names the stretch", "edges stretch from" in report[0] and "Shirt_Bea" in report[0], report[0])
check("a garment 5 mm off the skin gets no note that it's far from it", "skin (the median" not in report[0], report[0])
check("the copy is selected and active, the garment isn't", fit.select_get() and not shirt.select_get()
      and bpy.context.view_layer.objects.active == fit)
check("the Penetration Report runs on the copy, against B: nothing under the skin",
      run(bpy.ops.mfb.penetration_report, [fit], armature=Bw.name, colours=True) == {"FINISHED"}
      and Bw[penetration.PROP_REPORT]["under"] == 0, report[0])
coloured = made_by([fit], Bw, A)
check("refit again, the copy of a coloured garment leaves the report's colours behind", coloured is not None
      and fit.data.get("mfb_penetration_colours") and not coloured[0].data.get("mfb_penetration_colours")
      and "MFB Penetration" not in coloured[0].data.color_attributes, report[0])
for o in coloured or ():
    bpy.data.objects.remove(o)

# --- weights: B's body's by default, the garment's own with Keep Weights
check("by default the copy has B's body weights, as Bind to Body gives them",
      {k for w in weights_of(fit) for k in w} <= {"spine", "pelvis"} and fit.parent == Bw
      and [m.object for m in fit.modifiers if m.type == "ARMATURE"] == [Bw]
      and np.allclose([sum(w.values()) for w in weights_of(fit)], 1.0, atol=1e-5))
probe = fit.copy()
probe.data = fit.data.copy()
scene.collection.objects.link(probe)
to_body([probe], Bw)
check("... the very weights Bind to Body gives the copy", weights_of(probe) == weights_of(fit))
bpy.data.objects.remove(probe)
paint(shirt, {"spine": 0.5, "pelvis": 0.5})                    # weights painted by hand
kept = [state(o) for o in (shirt, skirt)]
own = made_by([shirt], A, Bw, keep_weights=True)
check("Keep Weights: the copy keeps the garment's weights", own is not None
      and weights_of(own[0]) == weights_of(shirt) and own[0].parent == Bw, report[0])
check("the garments themselves don't change", [state(o) for o in (shirt, skirt)] == kept)

# --- the copies follow B, not A, in both weight modes
kc_own = own[0]
check("Keep Weights: the copy's Armature modifier is on B", [m.object for m in kc_own.modifiers
                                                             if m.type == "ARMATURE"] == [Bw])
rest_fit, rest_own = shown(fit), shown(kc_own)
pb = A.pose.bones["spine"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = (0.4, 0, 0)
bpy.context.view_layer.update()
check("posing A moves A's shirt and neither copy", np.abs(shown(fit) - rest_fit).max() < 1e-9
      and np.abs(shown(kc_own) - rest_own).max() < 1e-9 and np.abs(shown(shirt) - in_rig(shirt, A)).max() > 0.01)
pb.rotation_euler = (0, 0, 0)
pb = Bw.pose.bones["spine"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = (0.4, 0, 0)
bpy.context.view_layer.update()
check("posing B moves both copies", np.abs(shown(fit) - rest_fit).max() > 0.01
      and np.abs(shown(kc_own) - rest_own).max() > 0.01)
pb.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()

# --- B's body disabled in the viewport, then B moved: the weights of B's body where B's rig puts it
w_shown = weights_of(fit)
bodyB.hide_viewport = True
Bw.matrix_world = Matrix.Translation((0.0, 0.0, 0.5))
bpy.context.view_layer.update()
copies = made_by([shirt], A, Bw)
check("B's body disabled in the viewport and B moved: the same weights as with it shown, at the same place on B",
      copies is not None and same_weights(weights_of(copies[0]), w_shown)
      and np.abs(in_rig(copies[0], Bw) - in_rig(fit, Bw)).max() < 1e-9, report[0])
for o in copies or ():
    bpy.data.objects.remove(o)
bodyB.hide_viewport = False
Bw.matrix_world = Matrix()
bpy.context.view_layer.update()

# --- a shape key moves with it
keyed = new_mesh("Keyed", *shirt_points(bodyA))
keyed.shape_key_add(name="Basis")
loose = keyed.shape_key_add(name="Loose")
looser = shirt_points(bodyA, 0.008)[0]
for kp, co in zip(loose.data, looser):
    kp.co = co
to_body([keyed], A)
copies = made_by([keyed], A, Bw)
check("a garment with a shape key is refit", copies is not None, report[0])
kc = copies[0]
keys = kc.data.shape_keys
check("the copy has its own shape keys, the same ones", keys is not None and keys != keyed.data.shape_keys
      and [kb.name for kb in keys.key_blocks] == ["Basis", "Loose"])
kc.data.shape_keys.key_blocks["Loose"].value = 1.0
kc.show_only_shape_key = True
kc.active_shape_key_index = 1
bpy.context.view_layer.update()
s, _ = signed_mm(kc, Bw)
check("the key moves with it: 8 mm off B's skin, as it was off A's", abs(np.median(s) - 8.0) < 0.5,
      f"median {np.median(s):.3f} mm")
still = new_mesh("Still", *shirt_points(bodyA))
still.shape_key_add(name="Basis")
still.shape_key_add(name="Same")                               # moves no vertex
for kp, co in zip(still.shape_key_add(name="Out").data, looser):
    kp.co = co
to_body([still], A)
real_smooth, smoothed, shares = refit.R.smooth, [0], []


def counted(*a, **kw):
    smoothed[0] += 1
    return real_smooth(*a, **kw)


refit.R.smooth = counted
try:
    still_copies = refit.refit(bpy.context, A, Bw, [still], progress=shares.append)[0]
finally:
    refit.R.smooth = real_smooth
sk = still_copies[0].data.shape_keys.key_blocks
key_co = lambda kb: np.array([kp.co for kp in kb.data])            # noqa: E731
check("a shape key that moves nothing takes the Basis's result: two smoothings for three shapes, the progress at a "
      "third, two thirds and all", smoothed[0] == 2 and np.array_equal(key_co(sk["Same"]), key_co(sk["Basis"]))
      and not np.array_equal(key_co(sk["Out"]), key_co(sk["Basis"])) and np.allclose(shares, [1 / 3, 2 / 3, 1.0]),
      f"{smoothed[0]} smoothings, progress {shares}")
for o in still_copies:
    bpy.data.objects.remove(o)
far_away = new_mesh("Faraway", *shirt_points(bodyA, 0.15))       # 15 cm off A's skin
to_body([far_away], A)
copies = made_by([far_away], A, Bw)
check("a garment 150 mm from A's skin is refit, with a note: check that it was made on A", copies is not None
      and "Faraway is 150 mm from Ada_rig's skin (the median of its vertices): check that it was made on Ada_rig"
      in report[0], report[0])

# --- a skirt over both legs: smoothing keeps it from tearing
old = in_rig(skirt, A)
e = edges_of(skirt)
torn = made_by([skirt], A, Bw, smooth_mm=0.0)
r0 = edge_ratios(old, in_rig(torn[0], Bw), e)
rel0 = around(r0, e, len(old))
copies = made_by([skirt], A, Bw)
r = edge_ratios(old, in_rig(copies[0], Bw), e)
rel = around(r, e, len(old))
check("without smoothing, the skirt tears between the legs", rel0.max() > 1.5, f"{rel0.max():.2f}")
check("smoothed: no edge stretches more than 1.5 times the median of the edges around it", rel.max() <= 1.5,
      f"{rel.max():.2f}")
check("smoothed: every stretch is between 0.5 and 2", 0.5 <= r.min() and r.max() <= 2.0, f"{r.min():.2f}-{r.max():.2f}")
skirt_b = in_rig(copies[0], Bw)

# --- a rigid button on the skirt
corners = np.array([(x, y, z) for x in (-0.01, 0.01) for y in (-0.004, 0.0) for z in (-0.01, 0.01)])
button = new_mesh("Button", corners + [0.0, -0.114, 0.7], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
                                                          (0, 2, 6, 4), (1, 5, 7, 3)])
paint(button, {"rigid": 1.0})
to_body([button], A)
gap = lambda c: np.linalg.norm(c[:, None] - c[None], axis=2)      # noqa: E731
loose_b = made_by([button], A, Bw, smooth_mm=0.0)              # unsmoothed: each corner goes its own way
whole = made_by([button], A, Bw, smooth_mm=0.0, rigid_group="rigid")
before = gap(in_rig(button, A))
check("without Rigid Parts, the button is stretched with the body", np.abs(gap(in_rig(loose_b[0], Bw)) - before).max()
      > 1e-4)
check("in the Rigid Parts group, its vertices keep their distances", np.abs(gap(in_rig(whole[0], Bw)) - before).max()
      < 1e-7, f"{np.abs(gap(in_rig(whole[0], Bw)) - before).max():.2e}")

# --- moved, turned and posed, and B in centimetres: the same fit
Bc, bodyC = character("Cid_rig", widen=1.2, scale=100.0, metres=False)
A.matrix_world = Matrix.LocRotScale(Vector((2.0, -1.0, 0.3)), Euler((0.2, 0.1, 1.2)).to_matrix(), Vector((1, 1, 1)))
Bc.matrix_world = Matrix.LocRotScale(Vector((-300.0, 50.0, 0.0)), Euler((0, 0, -2.0)).to_matrix(), Vector((1, 1, 1)))
for arm, bone in ((A, "thigh_l"), (Bc, "thigh_r")):
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0.5, 0, 0.3)
bpy.context.view_layer.update()
copies = made_by([skirt], A, Bc)
cm = in_rig(copies[0], Bc)
off = np.abs(cm / 100.0 - skirt_b).max() * 1000.0
check("A moved, turned and posed, B in centimetres, moved, turned and posed: the same fit, to 0.01 mm",
      copies is not None and off < 0.01, f"{off:.2e} mm" if copies else report[0])
for arm in (A, Bc):
    arm.matrix_world = Matrix()
    for pb in arm.pose.bones:
        pb.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
turn = Matrix.Rotation(0.4, 4, "Y") @ Matrix.Rotation(0.3, 4, "Z")
shirt_co, shirt_faces = shirt_points(bodyA)
turned = new_mesh("Turned", np.array(shirt_co) @ np.array(turn.inverted())[:3, :3].T, shirt_faces)
turned.matrix_world = turn                                      # where the shirt is, turned as an object
to_body([turned], A)
upright = made_by([turned], A, Bw)
Bw.matrix_world = Matrix.LocRotScale(Vector((0.5, 0.0, 0.0)), Euler((0.0, 0.0, 0.3)).to_matrix(),
                                     Vector((1.0, 1.0, 1.6)))
bpy.context.view_layer.update()
sheared = made_by([turned], A, Bw)
off = (np.abs(in_rig(sheared[0], Bw) - in_rig(upright[0], Bw)).max() * 1000.0 if sheared and upright else math.inf)
check("B scaled unevenly: the copy of a garment turned on A keeps the shear that puts it in place, to 0.001 mm",
      sheared is not None and sheared[0].parent == Bw and off < 1e-3, f"{off:.2e} mm {report[0]}")
Bw.matrix_world = Matrix()
bpy.context.view_layer.update()

# --- a piece keeps following its garment
check("bind a button to the shirt", run(bpy.ops.mfb.bind_to_garment, [button, shirt], active=shirt) == {"FINISHED"},
      report[0])
copies = made_by([button, shirt], A, Bw, keep_weights=True)
pair = {o.name.split("_")[0]: o for o in copies or ()}
check("refit with Keep Weights, the button's copy follows the shirt's copy",
      copies is not None and garment.garment_of(pair["Button"]) == pair["Shirt"], report[0])
alone = made_by([button], A, Bw, keep_weights=True)
check("refit alone, it no longer follows the shirt, and says so", alone is not None
      and garment.garment_of(alone[0]) is None and "no longer follows Shirt" in report[0], report[0])
copies = made_by([button, shirt], A, Bw)
pair = {o.name.split("_")[0]: o for o in copies or ()}
probe = None
if copies:
    probe = pair["Button"].copy()
    probe.data = pair["Button"].data.copy()
    scene.collection.objects.link(probe)
    run(bpy.ops.mfb.bind_to_garment, [probe, pair["Shirt"]], active=pair["Shirt"])
check("refit with B's body weights, the button's copy is bound again to the shirt's copy: the weights Bind to Garment "
      "gives it there", copies is not None and garment.garment_of(pair["Button"]) == pair["Shirt"]
      and weights_of(pair["Button"]) == weights_of(probe) and weights_of(pair["Button"]) != weights_of(button)
      and bool(garment._link(pair["Button"])["same_per_part"]), report[0])
if probe is not None:
    bpy.data.objects.remove(probe)
alone = made_by([button], A, Bw)
check("... refit alone, it has B's body weights, no longer follows the shirt, and says so", alone is not None
      and garment.garment_of(alone[0]) is None
      and "has Bea_rig's body weights, and no longer follows Shirt" in report[0], report[0])
tag = new_mesh("Tag", [(-0.002, -0.157, 0.9855), (0.002, -0.157, 0.9855), (0.002, -0.157, 0.9895),
                       (-0.002, -0.157, 0.9895)], [(0, 1, 2, 3)])        # across the shirt's pelvis and spine rows
to_body([tag], A)
run(bpy.ops.mfb.bind_to_garment, [tag, shirt], active=shirt)
joints = lambda o: max(len(w) for w in weights_of(o))           # noqa: E731
free = made_by([tag, shirt], A, Bw)
capped = made_by([tag, shirt], A, Bw, max_influences=1)
tags = [next(o for o in c if o.name.startswith("Tag")) for c in (free or [], capped or []) if c]
check("re-bound to its garment's copy, a piece keeps to the refit's Influences per Vertex and records it; without "
      "one, it keeps its own (0, the DNA's limit)",
      len(tags) == 2 and joints(tags[0]) == 2 and joints(tags[1]) == 1
      and int(garment._link(tags[1])["influences"]) == 1 and int(garment._link(tags[0])["influences"]) == 0,
      f"{[joints(t) for t in tags]} joints; {report[0]}")
run(bpy.ops.mfb.bind_to_garment, [tag, shirt], active=shirt, max_influences=16)
wide = made_by([tag, shirt], A, Bw)
wide_tag = next((o for o in wide or () if o.name.startswith("Tag")), None)
check("... and one bound with more than the refit's limit (16, over the body DNA's 8 here) is bound with 8, as the "
      "report says", wide_tag is not None and int(garment._link(wide_tag)["influences"]) == 8 and joints(wide_tag) <= 8
      and "up to 8 joints per vertex" in report[0], report[0])
# R1-3: a loop made by hand
looped = [new_mesh(n, *shirt_points(bodyA, 0.007)) for n in ("Hoop", "Loop")]
to_body(looped, A)
for a, b in (looped, looped[::-1]):
    a[bind.PROP_GARMENT] = {"garment": b, "same_per_part": True, "influences": 0}
copies = made_by(looped, A, Bw)
check("pieces that follow each other in a loop (made by hand) keep B's body weights, with no link, and the report "
      "says why", copies is not None and all(garment._link(c) is None for c in copies)
      and "follow each other in a loop" in report[0], report[0])
edit = shirt.modifiers.new("Weights", "VERTEX_WEIGHT_EDIT")      # changes its weights before its Armature modifier
edit.vertex_group = "spine"
with bpy.context.temp_override(object=shirt, active_object=shirt):
    bpy.ops.object.modifier_move_to_index(modifier=edit.name, index=0)
copies = made_by([button, shirt], A, Bw)
pair = {o.name.split("_")[0]: o for o in copies or ()}
check("... when the shirt's copy can't hold pieces, the button's copy keeps B's body weights, and the report says why",
      copies is not None and garment.garment_of(pair["Button"]) is None
      and f"keep Bea_rig's body weights, and don't follow their garments' copies: {pair['Shirt'].name} has modifiers "
      "that change its weights" in report[0], report[0])
shirt.modifiers.remove(edit)

# --- refusals
face = A.data
bpy.context.view_layer.objects.active = A
bpy.ops.object.mode_set(mode="EDIT")
jaw = face.edit_bones.new("FACIAL_C_Jaw")
jaw.head, jaw.tail, jaw.parent = (0, -0.05, 1.45), (0, -0.1, 1.45), face.edit_bones["spine"]
bpy.ops.object.mode_set(mode="OBJECT")
mask = new_mesh("Mask", *shirt_points(bodyA))
to_body([mask], A)
paint(mask, {"FACIAL_C_Jaw": 0.3})
refused("Keep Weights with face joints, to a rig without them", "doesn't have (FACIAL_C_Jaw)", [mask], A, Bw,
        keep_weights=True)
check("... and without Keep Weights it goes", made_by([mask], A, Bw) is not None, report[0])
Bw.data.bones["spine"].use_deform = False
refused("Keep Weights, with a joint that doesn't deform on B", "don't deform on Bea_rig (spine)", [shirt], A, Bw,
        keep_weights=True)
Bw.data.bones["spine"].use_deform = True
gainer = new_mesh("Gainer", *shirt_points(bodyA))
to_body([gainer], A)
A.data.bones["thigh_r"].use_deform = False
paint(gainer, {"thigh_r": 0.2})                                 # a group that doesn't move it on A
refused("Keep Weights, with a vertex group that doesn't move the garment on A but is a joint of B",
        "vertex groups thigh_r don't move it on Ada_rig", [gainer], A, Bw, keep_weights=True)
A.data.bones["thigh_r"].use_deform = True
order = np.random.default_rng(3).permutation(len(BODY[0]))
Br, _ = character("Rex_rig", widen=1.2, order=order)
refused("a body with its vertices in another order", "don't have the same faces on the same vertices", [shirt], A, Br)
Bl, _ = character("Lou_rig", widen=1.2, lod=1)
refused("a body without LOD 0", "no LOD 0 body mesh", [shirt], A, Bl)
Bn, bodyN = character("Nan_rig", widen=1.2)
for name in ("spine", "pelvis"):
    bodyN.vertex_groups.remove(bodyN.vertex_groups[name])
refused("the new body has no weight under the garment: the copies made are taken back, shape keys too",
        "vertices of the copy of Keyed would get no weight", [keyed, skirt], A, Bn)
refused("Copy From Head Too, to a rig without a head", "holds no head skin mesh", [shirt], A, Bw, from_head=True)
boned = new_mesh("Boned", *shirt_points(bodyA))
to_body([boned], A)
boned.parent_type, boned.parent_bone = "BONE", "spine"
bpy.context.view_layer.update()
refused("a garment parented to a joint", "Boned is parented to Ada_rig by Bone", [boned], A, Bw)
for mark in refit.PREVIEW_MARKS:
    shown_lod = new_mesh("Shown", *shirt_points(bodyA))
    to_body([shown_lod], A)
    shown_lod[mark] = {"id": 1}
    refused(f"a garment under a game LOD preview ({mark})", "is shown or hidden by a game LOD preview", [shown_lod],
            A, Bw)
flat = new_mesh("Flat", *shirt_points(bodyA))
to_body([flat], A)
flat.scale = (1.0, 0.0, 1.0)
bpy.context.view_layer.update()
refused("a garment of zero scale", "Flat has a scale of zero", [flat], A, Bw)
flat.scale = (1.0, 1.0, 1.0)
flat.matrix_parent_inverse = Matrix.Diagonal((1.0, 1.0, 0.0, 1.0))
bpy.context.view_layer.update()
refused("a garment whose parenting has a scale of zero", "Flat has a scale of zero", [flat], A, Bw)
Bw.scale = (1.0, 0.0, 1.0)
bpy.context.view_layer.update()
refused("a rig of zero scale", "Bea_rig has a scale of zero", [shirt], A, Bw)
Bw.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()
Bp, bodyP = character("Pia_rig", widen=1.2)
bodyP.data.name = "Pia_skin"                                    # renamed, but recorded as the LOD 0 body
Bp[PROP_SKIN] = {"body": bodyP}
lod1 = bodyP.copy()
lod1.data = bodyP.data.copy()
lod1.data.name = "body_lod1_mesh"
scene.collection.objects.link(lod1)
for vg in list(lod1.vertex_groups):
    lod1.vertex_groups.remove(vg)
paint(lod1, {"thigh_l": 1.0})
bpy.context.view_layer.update()
copies = made_by([shirt], A, Bp)
check("the weights come from the LOD 0 body the fit used, recorded at assembly, not from a LOD 1 body named as one",
      bind.character_mesh(Bp, "body") == lod1 and penetration.skin_meshes(bpy.context, Bp) == [bodyP]
      and copies is not None and {k for w in weights_of(copies[0]) for k in w} == {"spine", "pelvis"}, report[0])
other = new_mesh("Other", *shirt_points(bodyA))
to_body([other], Bw)
refused("a garment bound to another character", "is bound to Bea_rig, not Ada_rig", [other], A, Br)
check("the garments still are as they were, bound to A", [shirt.parent, skirt.parent] == [A, A]
      and state(skirt) == kept[1])

# --- modifiers that read A's objects: B's on the copy, or refused
wrapped = new_mesh("Wrapped", *shirt_points(bodyA))
to_body([wrapped], A)
wrap = wrapped.modifiers.new("Wrap", "SHRINKWRAP")
wrap.target, wrap.offset = bodyA, 0.005
tree = bpy.data.node_groups.new("Reads", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
skin_input = tree.interface.new_socket("Skin", in_out="INPUT", socket_type="NodeSocketObject").identifier
gap_socket = tree.interface.new_socket("Gap", in_out="INPUT", socket_type="NodeSocketFloat")
gap_socket.subtype = "DISTANCE"
gap_input = gap_socket.identifier
tree.links.new(tree.nodes.new("NodeGroupInput").outputs[0], tree.nodes.new("NodeGroupOutput").inputs[0])
nodes = wrapped.modifiers.new("Reads", "NODES")
nodes.node_group = tree
wrapped.modifiers.new("Empty", "NODES")                       # a Geometry Nodes modifier without a node tree
object_input(nodes, skin_input, bodyA)
object_input(nodes, gap_input, 0.01)
copies = made_by([wrapped], A, Bw)
wc = copies[0] if copies else None
check("a Shrinkwrap and a Geometry Nodes input on A's body read B's body on the copy, and the report says so",
      wc is not None and wc.modifiers["Wrap"].target == bodyB and object_input(wc.modifiers["Reads"], skin_input) == bodyB
      and wrap.target == bodyA and object_input(nodes, skin_input) == bodyA
      and "modifiers Reads, Wrap read Bea_rig's objects in place of Ada_rig's" in report[0], report[0])
if wc is not None:
    rest_wc = shown(wc)
    A.matrix_world = Matrix.Translation((1.0, 0.5, 0.0))
    A.pose.bones["spine"].rotation_euler = (0.4, 0, 0)
    bpy.context.view_layer.update()
    check("... so moving and posing A leaves the copy as it shows", np.abs(shown(wc) - rest_wc).max() < 1e-9)
    A.matrix_world = Matrix()
    A.pose.bones["spine"].rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
patch = new_mesh("Patch", *shirt_points(bodyA, 0.006))
to_body([patch], A)
patch.modifiers.new("OnShirt", "SHRINKWRAP").target = wrapped
copies = made_by([patch, wrapped], A, Bw)
made = {o.name.split("_")[0]: o for o in copies or ()}
check("a Shrinkwrap on another garment refit with it reads that garment's copy",
      copies is not None and made["Patch"].modifiers["OnShirt"].target == made["Wrapped"], report[0])
refused("refit alone, that Shrinkwrap would read A's garment", "modifier OnShirt reads Wrapped, of Ada_rig, which has "
        "no match on Bea_rig", [patch], A, Bw)
marker = bpy.data.objects.new("Ada_marker", None)
scene.collection.objects.link(marker)
marker.parent = A
cast = new_mesh("Cast", *shirt_points(bodyA))
to_body([cast], A)
cm_ = cast.modifiers.new("Cast", "CAST")
cm_.object = marker
refused("a modifier on that reads another object of A's", "modifier Cast reads Ada_marker, of Ada_rig, which has no "
        "match on Bea_rig", [cast], A, Bw)
cm_.show_viewport = cm_.show_render = False
copies = made_by([cast], A, Bw)
check("... turned off, the copy keeps it, and the report says so", copies is not None
      and copies[0].modifiers["Cast"].object == marker and "Cast, off, still read Ada_rig's objects" in report[0],
      report[0])
hooked = new_mesh("Hooked", *shirt_points(bodyA))
to_body([hooked], A)
hooked.modifiers.new("Hook", "HOOK").object = A
refused("a Hook on A's rig, bound to it as it was", "modifier Hook is bound to Ada_rig", [hooked], A, Bw)
deeper = bpy.data.objects.new("Ada_marker2", None)
scene.collection.objects.link(deeper)
deeper.parent = marker                                         # under A, two levels down
cast2 = new_mesh("Cast2", *shirt_points(bodyA))
to_body([cast2], A)
cast2.modifiers.new("Cast", "CAST").object = deeper
refused("a modifier on that reads an object two levels under A", "modifier Cast reads Ada_marker2, of Ada_rig", [cast2],
        A, Bw)
held = bpy.data.collections.new("Ada_things")
scene.collection.children.link(held)
held.objects.link(deeper)
cut = new_mesh("Cut", *shirt_points(bodyA))
to_body([cut], A)
boolean = cut.modifiers.new("Cut", "BOOLEAN")
boolean.operand_type, boolean.collection = "COLLECTION", held
refused("a Boolean on a collection holding an object of A's", "modifier Cut reads the collection Ada_things", [cut], A,
        Bw)
draped = new_mesh("Draped", *shirt_points(bodyA))
to_body([draped], A)
cloth = draped.modifiers.new("Cloth", "CLOTH")
cloth.collision_settings.collection = held
refused("a Cloth colliding with a collection that holds an object of A's (in its collision settings)",
        "modifier Cloth reads the collection Ada_things", [draped], A, Bw)
cloth.collision_settings.collection = None
cloth.settings.effector_weights.collection = held
refused("a Cloth moved by the forces of such a collection (in its settings' effector weights)",
        "modifier Cloth reads the collection Ada_things", [draped], A, Bw)
cloth.settings.effector_weights.collection = None
loose = new_mesh("Ada_loose", *shirt_points(bodyA, 0.01))      # deformed by A's rig, not parented to it
loose.modifiers.new("Armature", "ARMATURE").object = A
loose_things = bpy.data.collections.new("Ada_loose_things")
scene.collection.children.link(loose_things)
loose_things.objects.link(loose)
cloth.collision_settings.collection = loose_things
refused("a Cloth colliding with a collection holding a mesh that A's rig deforms, without parenting",
        "modifier Cloth reads the collection Ada_loose_things, which holds objects of Ada_rig", [draped], A, Bw)
cloth.show_viewport = cloth.show_render = False
copies = made_by([draped], A, Bw)
check("... turned off, the copy keeps it, and the report says so", copies is not None
      and copies[0].modifiers["Cloth"].collision_settings.collection == loose_things
      and "Cloth, off, still read Ada_rig's objects" in report[0], report[0])
cloth.show_viewport = cloth.show_render = True
cloth.collision_settings.collection = None
shrunk = new_mesh("Shrunk", *shirt_points(bodyA))
to_body([shrunk], A)
shrunk.modifiers.new("Wrap", "SHRINKWRAP").target = loose
refused("a Shrinkwrap on that mesh", "modifier Wrap reads Ada_loose, of Ada_rig, which has no match on Bea_rig",
        [shrunk], A, Bw)
painted = new_mesh("Painted", *shirt_points(bodyA))
to_body([painted], A)
paint_mod = painted.modifiers.new("Paint", "DYNAMIC_PAINT")
with bpy.context.temp_override(object=painted, active_object=painted):
    bpy.ops.dpaint.type_toggle(type="CANVAS")
paint_mod.canvas_settings.canvas_surfaces[0].brush_collection = held
refused("a Dynamic Paint canvas whose surface takes brushes from such a collection", "modifier Paint reads the "
        "collection Ada_things", [painted], A, Bw)
paint_mod.show_viewport = paint_mod.show_render = False
copies = made_by([painted], A, Bw)
check("... turned off, the copy keeps it, and the report says so", copies is not None
      and copies[0].modifiers["Paint"].canvas_settings.canvas_surfaces[0].brush_collection == held
      and "Paint, off, still read Ada_rig's objects" in report[0], report[0])
inner = bpy.data.node_groups.new("Inner", "GeometryNodeTree")
inner.nodes.new("GeometryNodeObjectInfo").inputs["Object"].default_value = bodyA
outer = bpy.data.node_groups.new("Outer", "GeometryNodeTree")
outer.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
outer.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
outer.links.new(outer.nodes.new("NodeGroupInput").outputs[0], outer.nodes.new("NodeGroupOutput").inputs[0])
outer.nodes.new("GeometryNodeGroup").node_tree = inner
inside = new_mesh("Inside", *shirt_points(bodyA))
to_body([inside], A)
gm = inside.modifiers.new("Inside", "NODES")
gm.node_group = outer
refused("an Object Info node on A's body, in a group inside the node tree that the copy would share",
        "modifier Inside reads Ada_rig_body, of Ada_rig, inside its node tree Outer", [inside], A, Bw)
gm.show_viewport = gm.show_render = False
copies = made_by([inside], A, Bw)
check("... turned off, the copy keeps it, and the report says so", copies is not None
      and "Inside, off, still read Ada_rig's objects" in report[0], report[0])

# --- drivers that read A
def driven_by(name, target, bone="spine"):
    obj = new_mesh(name, *shirt_points(bodyA))
    obj.shape_key_add(name="Basis")
    to_body([obj], A)
    fc = obj.shape_key_add(name="Bend").driver_add("value")
    var = fc.driver.variables.new()
    var.name, var.type = "turn", "TRANSFORMS"
    var.targets[0].id = target
    var.targets[0].bone_target, var.targets[0].transform_type = bone, "ROT_X"
    fc.driver.expression = "turn"
    return obj, fc


driven, fc = driven_by("Driven", A)
copies = made_by([driven], A, Bw)
dk = copies[0].data.shape_keys if copies else None
check("a shape key driven by a joint of A's is driven by B's on the copy, not on the garment", dk is not None
      and dk.animation_data is not None and dk != driven.data.shape_keys
      and dk.animation_data.drivers[0].driver.variables["turn"].targets[0].id == Bw
      and fc.driver.variables["turn"].targets[0].id == A and "drivers read Bea_rig's objects" in report[0], report[0])
far, fc = driven_by("Far", marker, "")
refused("a driver that reads another object of A's", 'driver of key_blocks["Bend"].value reads Ada_marker, of Ada_rig',
        [far], A, Bw)
fc.mute = True
copies = made_by([far], A, Bw)
check("... muted, the copy keeps it, and the report says so", copies is not None
      and 'drivers of key_blocks["Bend"].value, muted, still read' in report[0], report[0])
jawed, _ = driven_by("Jawed", A, "FACIAL_C_Jaw")
refused("a driver that reads a joint B doesn't have", "reads the joint FACIAL_C_Jaw, which Bea_rig doesn't have",
        [jawed], A, Bw)


def driven_prop(name, idb, path, id_type="OBJECT"):
    obj = new_mesh(name, *shirt_points(bodyA))
    obj.shape_key_add(name="Basis")
    to_body([obj], A)
    fc = obj.shape_key_add(name="Bend").driver_add("value")
    var = fc.driver.variables.new()
    var.name, var.type = "prop", "SINGLE_PROP"
    var.targets[0].id_type = id_type
    var.targets[0].id = idb
    var.targets[0].data_path = path
    fc.driver.expression = "prop"
    return obj


def driver_target(obj):
    return obj.data.shape_keys.animation_data.drivers[0].driver.variables[0].targets[0].id


shared = bpy.data.objects.new("AAA_shared", A.data)             # another object of A's armature, listed before A
posed = driven_prop("Posed", A, 'pose.bones["spine"].rotation_euler[0]')
bones = driven_prop("Bones", A.data, 'bones["spine"].head_local[2]', "ARMATURE")
copies = made_by([posed, bones], A, Bw)
made = {o.name.split("_")[0]: o for o in copies or ()}
check("Single Property drivers on a joint of A's and on A's armature (which another object shares, listed first) "
      "read B's on the copy", list(bpy.data.objects).index(shared) < list(bpy.data.objects).index(A) and copies is not None
      and driver_target(made["Posed"]) == Bw and driver_target(made["Bones"]) == Bw.data
      and driver_target(posed) == A and driver_target(bones) == A.data, report[0])
refused("a Single Property driver on a joint B doesn't have",
        "reads pose.bones[\"FACIAL_C_Jaw\"].location[0] of Ada_rig, which Bea_rig doesn't have",
        [driven_prop("JawProp", A, 'pose.bones["FACIAL_C_Jaw"].location[0]')], A, Bw)
A["only_on_a"] = 1.0
refused("a Single Property driver on a property B doesn't have", "reads [\"only_on_a\"] of Ada_rig, which Bea_rig "
        "doesn't have", [driven_prop("Custom", A, '["only_on_a"]')], A, Bw)

# --- a rig in centimetres: the copy's modifiers have their distances in its units
copies = made_by([wrapped], A, Bc)
wcm = copies[0] if copies else None
on_cm = signed_mm(wcm, Bc)[0] / 100.0 if wcm else np.zeros(1)     # Cid's units are centimetres
check("to a rig in centimetres: the Shrinkwrap's offset and the node input's distance are multiplied by 100, the "
      "garment's aren't", wcm is not None and abs(wcm.modifiers["Wrap"].offset - 0.5) < 1e-6
      and abs(object_input(wcm.modifiers["Reads"], gap_input) - 1.0) < 1e-6 and abs(wrap.offset - 0.005) < 1e-9
      and abs(object_input(nodes, gap_input) - 0.01) < 1e-8 and "have their distances in Cid_rig's units" in report[0],
      report[0])
check("... so the copy shows 5 mm off Cid's skin, as the garment is off A's", abs(np.median(on_cm) - 5.0) < 0.5,
      f"median {np.median(on_cm):.3f} mm")
back = made_by([wcm], Bc, A) if wcm else None
on_m = signed_mm(back[0], A)[0] if back else np.zeros(1)
check("and back to A in metres: 0.005 again, 5 mm off A's skin", back is not None
      and abs(back[0].modifiers["Wrap"].offset - 0.005) < 1e-9 and abs(np.median(on_m) - 5.0) < 0.5
      and back[0].modifiers["Wrap"].target == bodyA, f"median {np.median(on_m):.3f} mm {report[0]}")
cloth.collision_settings.distance_min = 0.004                  # its self distance stays 0.015: at most 0.1 in Blender
draped.modifiers.new("Collision", "COLLISION")
draped.collision.thickness_outer = 0.003                         # Blender doesn't mark it as a length
draped.collision.thickness_inner = 0.2                           # 20 in centimetres: more than Blender's 1 at most
copies = made_by([draped], A, Bc)
dc = copies[0] if copies else None
check("to a rig in centimetres: the Cloth's collision distances and the Collision's thickness are multiplied by 100, "
      "the garment's aren't; one past Blender's limit is at the limit, and named; the report says the simulations may "
      "hold more", dc is not None and abs(dc.modifiers["Cloth"].collision_settings.distance_min - 0.4) < 1e-6
      and abs(dc.modifiers["Cloth"].collision_settings.self_distance_min - 0.1) < 1e-6
      and abs(dc.collision.thickness_outer - 0.3) < 1e-6 and abs(cloth.collision_settings.distance_min - 0.004) < 1e-9
      and abs(draped.collision.thickness_outer - 0.003) < 1e-9 and abs(dc.collision.thickness_inner - 1.0) < 1e-6
      and abs(dc.modifiers["Cloth"].settings.gravity[2] - cloth.settings.gravity[2]) < 1e-9
      and "Cloth, Collision have their distances in Cid_rig's units" in report[0]
      and "settings Cloth: collision_settings.self_distance_min, Collision: settings.thickness_inner can't hold their "
      "distances in Cid_rig's units, past what Blender allows them" in report[0]
      and "Cloth, Collision may hold sizes or rates that weren't changed" in report[0], report[0])
cloth.collision_settings.keyframe_insert("distance_min", frame=1)
refused("to a rig in centimetres, a distance inside a Cloth's settings with keyframes",
        "modifier Cloth has its collision_settings.distance_min animated or driven", [draped], A, Bc)
animated = new_mesh("Animated", *shirt_points(bodyA))
to_body([animated], A)
am = animated.modifiers.new("Wrap", "SHRINKWRAP")
am.target, am.offset = bodyA, 0.005
driver = am.driver_add("offset")
driver.driver.expression = "0.005"
refused("to a rig in centimetres, a distance a driver sets", "modifier Wrap has its offset animated or driven",
        [animated], A, Bc)
check("... the same, to a rig in metres, goes", made_by([animated], A, Bw) is not None, report[0])
driver.mute = True
copies = made_by([animated], A, Bc)
check("... and with the driver muted, to centimetres too", copies is not None
      and abs(copies[0].modifiers["Wrap"].offset - 0.5) < 1e-6, report[0])
am.driver_remove("offset")
am.keyframe_insert("offset", frame=1)
refused("to a rig in centimetres, a distance with keyframes", "modifier Wrap has its offset animated or driven",
        [animated], A, Bc)

# --- nails made with Make Nails sit on one joint each: the skin's weights would bend them, so they are left out
nails = new_mesh("Ada Fingernails", *tube((0, 0), 1.2, 1.25, 0.31, 0.16, 3, 12))
paint(nails, {"spine": 1.0})
nails.parent = A
nails.modifiers.new("Armature", "ARMATURE").object = A
nails[nail_maker.PROP] = {"digits": "FINGERS"}
bpy.context.view_layer.update()
kept_nails = state(nails)
copies = made_by([skirt, nails], A, Bw)
check("nails made with Make Nails are left out and named, with Make Nails for the other character; the skirt "
      "selected with them is refit", copies is not None and [c.name.split(".")[0] for c in copies] == ["Skirt_Bea"]
      and "Ada Fingernails were left out" in report[0] and "Make Nails" in report[0] and state(nails) == kept_nails,
      f"{[c.name for c in copies or ()]} {report[0]}")
for o in copies or ():
    bpy.data.objects.remove(o)
refused("only nails made with Make Nails", "Make Nails", [nails], A, Bw)
blocks = len(bpy.data.objects)
try:
    refit.refit(bpy.context, A, Bw, [nails])
    said = "refit"
except refit.Refused as e:
    said = f"Refused: {e}"
check("... and refit.refit refuses them too, making nothing", said.startswith("Refused") and "Make Nails" in said
      and len(bpy.data.objects) == blocks, said)
for o in [o for o in bpy.data.objects if o.name.split(".")[0] == "Ada Fingernails_Bea"]:
    bpy.data.objects.remove(o)
bpy.data.objects.remove(nails)

# --- a failure while the copies are made takes back those already made
real_set = refit.MIO.set_positions
calls = [0]


def failing(me, co):
    calls[0] += 1
    if calls[0] == 2:
        raise RuntimeError("made to fail")
    real_set(me, co)


blocks = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys))
refit.MIO.set_positions = failing
try:
    refit.refit(bpy.context, A, Bw, [keyed, skirt])
    failed = False
except RuntimeError:
    failed = True
finally:
    refit.MIO.set_positions = real_set
check("a failure while the second copy is made: the error comes through, and no copy is left",
      failed and calls[0] == 2 and (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys)) == blocks)

# --- a head on one character only
head = new_mesh("Bea_head", *tube((0, 0), 1.5, 1.75, 0.09, 0.1, 6, 12))
head.data.name = "head_lod0_mesh"
head["mfb_role"], head["mfb_mesh_index"] = "head", 1
head.parent = Bw
copies = made_by([shirt], A, Bw)
check("only one character has a head: the report says only the bodies were used",
      copies is not None and "Ada_rig has no LOD 0 head: only the bodies were used" in report[0], report[0])


# --- a combined skeleton to split ones: A's rig is To's body rig, A's head To's head
headA = new_mesh("Ada_head", *tube((0, 0), 1.5, 1.75, 0.09, 0.1, 6, 12))
headA.data.name = "head_lod0_mesh"
headA["mfb_role"], headA["mfb_mesh_index"] = "head", 1
headA.parent = A
Ds, bodyD = character("Dan_body_rig", widen=1.2)
Dh = bpy.data.objects.new("Dan_head_rig", bpy.data.armatures.new("Dan_head_rig"))
scene.collection.objects.link(Dh)
bpy.context.view_layer.objects.active = Dh
bpy.ops.object.mode_set(mode="EDIT")
eb = Dh.data.edit_bones.new("head")
eb.head, eb.tail = (0, 0, 1.5), (0, 0, 1.7)
bpy.ops.object.mode_set(mode="OBJECT")
follow = Dh.pose.bones["head"].constraints.new("COPY_TRANSFORMS")
follow.name, follow.target, follow.subtarget = penetration.FOLLOW_BODY + "head", Ds, "spine"
headD = new_mesh("Dan_head", *tube((0, 0), 1.5, 1.75, 0.108, 0.1, 6, 12))
headD.data.name = "head_lod0_mesh"
headD["mfb_role"], headD["mfb_mesh_index"] = "head", 1
headD.parent = Dh
Ds.matrix_world, Dh.matrix_world = Matrix.Translation((2.0, 0.0, 0.0)), Matrix.Translation((-3.0, 1.0, 0.0))
bpy.context.view_layer.update()
collar = new_mesh("Collar", *shirt_points(bodyA))
to_body([collar], A)
collar.modifiers.new("Cast", "CAST").object = A
collar.modifiers.new("Wrap", "SHRINKWRAP").target = headA
copies = made_by([collar], A, Ds)
check("combined skeleton to split ones: a modifier on A's rig reads To's body rig, one on A's head To's head",
      penetration.skin_meshes(bpy.context, Ds) == [bodyD, headD] and copies is not None
      and copies[0].modifiers["Cast"].object == Ds and copies[0].modifiers["Wrap"].target == headD
      and "only the bodies" not in report[0], report[0])
back = made_by(copies, Ds, A) if copies else None
check("... and back, split to combined: To's body rig and head are A's", back is not None
      and back[0].modifiers["Cast"].object == A and back[0].modifiers["Wrap"].target == headA, report[0])


# ---------------------------------------------------------------- Epic's archetype
if args:
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder
    from mfb.blender import meshio as MIO

    mfb.unregister()
    reset_scene()
    mfb.register()
    scan = scan_folder(args[0])
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Ada", blend_shapes=False,
                                   materials=False, face_board=False))
    A = res["armatures"]["body"]
    bodyA = bind.character_mesh(A, "body")
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Bea", blend_shapes=False,
                                   materials=False, face_board=False, metres=False))
    Bw = res["armatures"]["body"]
    bodyB = bind.character_mesh(Bw, "body")
    co = MIO.positions(bodyB.data, np.float64) * [1.2, 1.0, 1.0]
    MIO.set_positions(bodyB.data, co)
    bodyB.data.update()
    bpy.context.view_layer.update()

    names = {g.index: g.name for g in bodyA.vertex_groups}
    top = [max(((names[g.group], g.weight) for g in v.groups), key=lambda t: t[1], default=("", 0.0))
           for v in bodyA.data.vertices]
    keep = ("spine_0", "upperarm_", "lowerarm_", "clavicle_")
    region = np.array([any(t[0].startswith(k) for k in keep) for t in top])
    firm = region & np.array([t[1] >= 0.9 and not t[0].startswith("clavicle_") for t in top])
    me = bodyA.data
    co, normal = MIO.positions(me, np.float64), MIO.vertex_normals(me, np.float64)
    pushed = co + 0.005 * normal
    faces = [p.vertices[:] for p in me.polygons if region[list(p.vertices)].all()]
    used = np.unique(np.concatenate(faces))
    where = np.full(len(co), -1)
    where[used] = np.arange(len(used))
    top_shirt = new_mesh("Top", pushed[used], [tuple(where[i] for i in f) for f in faces])
    measured = firm[used]
    check("archetype: bind the top (A's torso and arms pushed out 5 mm)", to_body([top_shirt], A) == {"FINISHED"},
          report[0])

    copies = made_by([top_shirt], A, A)
    moved = np.abs(in_rig(copies[0], A) - in_rig(top_shirt, A)).max() * 1000.0 if copies else math.inf
    check("archetype: A onto A moves no vertex by more than 0.001 mm", moved < 1e-3, f"{moved:.2e} mm {report[0]}")
    check("archetype: both heads are used", copies is not None and "only the bodies" not in report[0], report[0])
    copies = made_by([top_shirt], A, Bw)
    check("archetype: refit to B, widened by 20 % and in centimetres", copies is not None, report[0])
    if copies:
        s, amb = signed_mm(copies[0], Bw)
        s, amb = s[measured], amb[measured]
        print(f"   signed distance to B's skin (mm): median {np.median(s):.3f}, 1% {np.percentile(s, 1):.3f}, "
              f"99% {np.percentile(s, 99):.3f}, min {s.min():.3f}, max {s.max():.3f}; {int(amb.sum())} ambiguous; "
              f"{report[0]}")
        check("archetype: the median signed distance is 5 mm +- 0.5 mm above B's skin", abs(np.median(s) - 5.0) < 0.5,
              f"{np.median(s):.3f} mm")
        firm = s[~amb]                                   # the first runs measured 4.79 to 5.03 mm here
        check("archetype: every vertex measured, but those nearest an open edge, is 4 to 6 mm above B's skin",
              firm.min() > 4.0 and firm.max() < 6.0, f"{firm.min():.3f} to {firm.max():.3f} mm")
        check("archetype: the copy has B's body weights", copies[0].parent == Bw
              and all(weights_of(copies[0])), report[0])

    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Cid", blend_shapes=False,
                                   materials=False, face_board=False, combine_skeletons=False))
    Cs = res["armatures"]["body"]
    Cs.matrix_world = Matrix.Translation((1.5, 0.0, 0.0))     # the body rig moved, its head rig left where it was
    bpy.context.view_layer.update()
    copies = made_by([top_shirt], A, Cs)
    moved = np.abs(in_rig(copies[0], Cs) - in_rig(top_shirt, A)).max() * 1000.0 if copies else math.inf
    check("archetype: onto the same character with split skeletons, its body rig moved: both heads used, nothing "
          "moves by more than 0.001 mm", moved < 1e-3 and "only the bodies" not in report[0],
          f"{moved:.2e} mm {report[0]}")

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)

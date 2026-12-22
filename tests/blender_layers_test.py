"""Headless test of Layer Check and Push In (blender/layers.py) on an assembled character.

blender -b --factory-startup --python-exit-code 1 --python tests/blender_layers_test.py -- <ArchetypeDNA folder> <out>

Two garments are made from the body's mesh (single-user, key-free copies with no character tags), patches around the
chest, so both are open: a shirt 3 mm out along the body's normals, a round patch of it (Poke) 9 mm out, and a
smaller jacket 6 mm out over it. The shirt reaches past the jacket's edges.
- Refusals, nothing written: nothing or one mesh selected, the body as the outer garment, a jacket turned inside
  out, the selection the wrong way round, a Solidify on the jacket.
- Layer Check at the rest pose: exactly the Poke vertices poke out, by about 3 mm; the shirt past the jacket's edges
  is uncovered, not poking; the report is stored on the jacket and the shirt coloured (red where it pokes out).
- Push In: the Poke vertices end the gap under the jacket, the shirt beyond the falloff keeps its coordinates, the
  report says none pokes out, its colours are refreshed; one undo gives it all back. Move: Outer moves the jacket out
  over the shirt instead, and the shirt stays: what still pokes out is said, with Crossing Faces to try.
- The jacket with a shape key (as Clothing Correctives make) that tightens it at frame 5: Layer Check over 1-5 finds
  the shirt poking out at frame 5, not at frame 1; Push In over the range pushes the shirt under it at frame 5, and
  gives the frame back. Move: Outer leaves the jacket out (shape keys), by name.
"""
import os
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind  # noqa: E402
from mfb.blender import layers as LB  # noqa: E402
from mfb.blender import penetration as PB  # noqa: E402
from mfb.core import layers as L  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.ctx import window_override  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
Path(out).mkdir(parents=True, exist_ok=True)
fails = 0
GAP = 1.0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


reset_scene()
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="L", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
body = bind.character_mesh(arm, "body")
scene = bpy.context.scene
last = {"error": "", "verdict": None, "message": None, "garments": None}

_verdict = LB._verdict
_message = LB.MFB_OT_layer_push_in._message


def spy_verdict(*a):
    out_ = _verdict(*a)
    last["verdict"] = out_[0]
    return out_


def spy_message(self, outer, inners, garments, *a):
    out_ = _message(self, outer, inners, garments, *a)
    last.update(message=out_[:2], details=out_[2], garments={g.name: g for g in garments})
    return out_


LB._verdict = spy_verdict
LB.MFB_OT_layer_push_in._message = spy_message


def run(op, objs, active, undo=False, **kw):
    """Run a Layer Check operator with these selected and `active` the outer garment."""
    last.update(error="", verdict=None, message=None, garments=None)
    with bpy.context.temp_override(selected_objects=list(objs), active_object=active):
        try:
            return getattr(bpy.ops.mfb, op)("EXEC_DEFAULT", undo, **kw)
        except RuntimeError as e:
            last["error"] = str(e).strip().splitlines()[-1]
            print("   refused:", last["error"])
            return {"CANCELLED"}


def stored(obj):
    r = obj.get(L.PROP_REPORT)
    return {k: (v.to_list() if hasattr(v, "to_list") else v) for k, v in r.items()} if r is not None else None


def mesh_points(obj) -> np.ndarray:
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def put(obj, co) -> None:
    obj.data.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    obj.data.update()


def skin_world(obj):
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    n = len(me.vertices)
    co, nrm = np.empty(n * 3), np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nrm)
    ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], nrm.reshape(-1, 3) @ m[:3, :3].T


def keep_only(obj, mask) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not mask[v.index]], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


rest_pts, rest_nrm = skin_world(body)
rest_nrm /= np.linalg.norm(rest_nrm, axis=1, keepdims=True)
band = (np.abs(rest_pts[:, 0]) < 0.03) & (rest_pts[:, 2] > 1.25) & (rest_pts[:, 2] < 1.35)
chest = rest_pts[band][np.argmin(rest_pts[band][:, 1])]


def near(point, radius):
    return lambda p: np.linalg.norm(p - point, axis=1) < radius


def garment(name, keep, out_m, poke=None, poke_m=0.0):
    """A garment from the body's mesh, `out_m` out along its normals and the vertices `poke` says `poke_m`, only those
    `keep` says. The poke's vertices go in a vertex group named Poke."""
    me = body.data.copy()
    me.name = name
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    if me.shape_keys:
        obj.shape_key_clear()
    obj.vertex_groups.clear()
    for k in list(obj.keys()):
        del obj[k]
    poked = poke(rest_pts) if poke is not None else np.zeros(len(rest_pts), bool)
    put(obj, rest_pts + np.where(poked, poke_m, out_m)[:, None] * rest_nrm)
    kept = keep(rest_pts)
    keep_only(obj, kept)
    sel = np.flatnonzero(poked[kept])
    if len(sel):
        obj.vertex_groups.new(name="Poke").add(sel.tolist(), 1.0, "REPLACE")
    return obj


def group(obj, name):
    g = obj.vertex_groups[name].index
    return np.array([any(x.group == g for x in v.groups) for v in obj.data.vertices])


def layer_signed(inner, outer, under=True):
    """(signed mm, uncovered) of a garment's vertices against another, as they show now."""
    surface = LB.LayerSurface(bpy.context, [outer], under=under)
    co, *_ = PB.evaluated(bpy.context, inner)
    return surface.signed(co)


shirt = garment("Shirt", near(chest, 0.16), 0.003, poke=near(chest, 0.025), poke_m=0.009)
jacket = garment("Jacket", near(chest, 0.11), 0.006)
poke = group(shirt, "Poke")
check("the fixture: a shirt with a poke under a smaller jacket", poke.sum() > 10 and len(shirt.data.vertices) >
      len(jacket.data.vertices) > 100, f"{poke.sum()} poke, {len(shirt.data.vertices)}/{len(jacket.data.vertices)}")
check("the operators are registered, and the Bind to Body panel draws",
      hasattr(bpy.ops.mfb, "layer_check") and hasattr(bpy.ops.mfb, "layer_push_in")
      and "MFB_PT_bind" in dir(bpy.types))

# --- refusals, nothing written
check("nothing selected is refused", run("layer_check", [], None) == {"CANCELLED"}
      and "Select the inner garments" in last["error"], last["error"])
check("one mesh selected is refused", run("layer_check", [jacket], jacket) == {"CANCELLED"}
      and "Select the inner garments too" in last["error"], last["error"])
check("the body as the outer garment is refused", run("layer_check", [shirt, body], body) == {"CANCELLED"}
      and "Penetration Report" in last["error"], last["error"])
check("the selection the wrong way round (the shirt active) is refused as such",
      run("layer_check", [jacket, shirt], shirt) == {"CANCELLED"} and "lie outside it" in last["error"]
      and L.PROP_REPORT not in shirt, last["error"])
flipped = garment("Flipped", near(chest, 0.11), 0.006)
flipped.data.flip_normals()
check("a jacket turned inside out is refused, and says how to fix it",
      run("layer_check", [shirt, flipped], flipped) == {"CANCELLED"} and "Recalculate Outside" in last["error"]
      and L.PROP_REPORT not in flipped and L.owned_colours(shirt.data) is None, last["error"])
bpy.data.objects.remove(flipped)
sol = jacket.modifiers.new("Solidify", "SOLIDIFY")
check("a Solidify on the jacket is refused", run("layer_check", [shirt, jacket], jacket) == {"CANCELLED"}
      and "Solidify" in last["error"], last["error"])
jacket.modifiers.remove(sol)

# --- Layer Check at the rest pose
ran = run("layer_check", [shirt, jacket], jacket)
r = stored(jacket)
print("  ", last["verdict"])
check("Layer Check runs", ran == {"FINISHED"}, last["error"])
s, unc = layer_signed(shirt, jacket)
check("exactly the Poke vertices covered by the jacket poke out", r is not None and r["poking"] == poke.sum()
      and np.array_equal(L.poking(s, unc), poke), f"{r and r['poking']} vs {poke.sum()}")
check("... by about 3 mm", r is not None and 2.5 < r["max_depth_mm"] < 3.5 and poke[r["worst_vertex"]],
      f"{r and r['max_depth_mm']:.2f}")
check("the shirt past the jacket's edges is uncovered, not poking", r is not None and r["uncovered"] > 100
      and not (unc & poke).any(), f"{r and r['uncovered']}")
check("the report names both garments and the frame", r is not None and r["outer"] == "Jacket"
      and r["inner"] == "Shirt" and r["frames"] == f"{scene.frame_current:g}", str(r))
attr = L.owned_colours(shirt.data)
c = LB.MIO.colours(attr) if attr is not None else None
check("the shirt is coloured: red to yellow where it pokes out, light grey uncovered", c is not None
      and (c[poke, 0] == 1.0).all() and (c[poke, 2] == 0.0).all() and np.allclose(c[unc, :3], 0.75),
      attr.name if attr else "no layer")
check("the status bar says how many poke out and how far", last["verdict"] is not None
      and last["verdict"].startswith(f"{poke.sum()} of {len(s)} vertices of Shirt poke out through Jacket"),
      str(last["verdict"]))

# --- Push In
bind_ok = True
with bpy.context.temp_override(selected_objects=[shirt, jacket], active_object=shirt):
    bind_ok = bpy.ops.mfb.bind_to_body(armature=arm.name) == {"FINISHED"}
check("both garments are bound to the rig", bind_ok and shirt.parent == arm and jacket.parent == arm)
co0, jco0 = mesh_points(shirt).copy(), mesh_points(jacket).copy()
before = stored(jacket)
bpy.ops.ed.undo_push(message="before Push In")
ran = run("layer_push_in", [shirt, jacket], jacket, undo=True, armature=arm.name, gap_mm=GAP, falloff_mm=20.0)
level, msg = last["message"] or ({""}, last["error"])
print("  ", msg)
check("Push In runs", ran == {"FINISHED"}, last["error"])
s, unc = layer_signed(shirt, jacket)
check("every Poke vertex ends at least the gap under the jacket", (s[poke] >= GAP - 0.05).all(),
      f"lowest {s[poke].min():.3f} mm")
far = np.min([np.linalg.norm(co0 - p, axis=1) for p in co0[poke]], axis=0) > 0.0201
check("the shirt beyond the falloff keeps its coordinates; the jacket doesn't move",
      np.array_equal(mesh_points(shirt)[far], co0[far]) and far.sum() > 100
      and np.array_equal(mesh_points(jacket), jco0), f"{far.sum()} far")
r = stored(jacket)
check("the report on the jacket: none pokes out", r is not None and r["poking"] == 0 and "worst_vertex" not in r,
      str(r))
check("the message says so", msg.startswith(f"Pushed in {poke.sum()} vertices poking out through Jacket, none pokes "
                                             "out now"), msg)
c = LB.MIO.colours(L.owned_colours(shirt.data))
check("the shirt's colours are refreshed: nothing red", not (c[:, 2] == 0.0).any(), str(c[poke][:2]))
names = ("Shirt", "Jacket", arm.name, body.name)
with bpy.context.temp_override(**window_override()):
    bpy.ops.ed.undo()
shirt, jacket, arm, body = (bpy.data.objects[n] for n in names)
scene = bpy.context.scene
check("one undo gives back the shirt and the report", np.array_equal(mesh_points(shirt), co0)
      and stored(jacket) == before, f"{stored(jacket)}")

ran = run("layer_push_in", [shirt, jacket], jacket, armature=arm.name, move="OUTER", gap_mm=GAP, falloff_mm=20.0)
level, msg = last["message"] or ({""}, last["error"])
print("  ", msg)
moved = np.linalg.norm(mesh_points(jacket) - jco0, axis=1) > 0
s, unc = layer_signed(shirt, jacket)
check("Move: Outer moves the jacket out over the poke, and the shirt stays", ran == {"FINISHED"} and moved.any()
      and np.array_equal(mesh_points(shirt), co0), last["error"] or f"{moved.sum()} moved")
still = int(L.poking(s, unc).sum())
check("... the shirt pokes out far less, and the message says what is left and what to try", still < poke.sum() / 3
      and (not still or (f"{still} still poke" in msg and any("try Crossing Faces" in d for d in last["details"]))),
      f"{still} still poking, {msg}")
put(jacket, jco0)
ran = run("layer_push_in", [shirt, jacket], jacket, armature=arm.name, move="OUTER", gap_mm=GAP, falloff_mm=20.0,
          faces=True)
level, msg = last["message"] or ({""}, last["error"])
print("  ", msg)
s, unc = layer_signed(shirt, jacket)
check("Move: Outer with Crossing Faces: none pokes out", ran == {"FINISHED"}
      and L.poking(s, unc).sum() == 0, f"{L.poking(s, unc).sum()} poking, {msg}")
put(jacket, jco0)

# --- a jacket that tightens at frame 5 by a shape key, as Clothing Correctives play one
jacket.shape_key_add(name="Basis")
tight = jacket.shape_key_add(name="calf_r_back_120")
jpts, jnrm = skin_world(jacket)
inv = np.linalg.inv(np.array(jacket.matrix_world))
tight.data.foreach_set("co", ((jpts - 0.004 * jnrm / np.linalg.norm(jnrm, axis=1, keepdims=True)) @ inv[:3, :3].T
                              + inv[:3, 3]).astype(np.float32).ravel())
tight.value = 0.0
tight.keyframe_insert("value", frame=1)
tight.value = 1.0
tight.keyframe_insert("value", frame=5)
scene.frame_set(1)
ran = run("layer_check", [shirt, jacket], jacket, use_range=True, frame_start=1, frame_end=5)
r = stored(jacket)
print("  ", last["verdict"])
check("over frames 1-5 the shirt pokes out through the tightened jacket, deepest at frame 5", ran == {"FINISHED"}
      and r["poking"] > poke.sum() and r["worst_frame"] == 5 and scene.frame_current == 1, f"{r}")
s1, u1 = layer_signed(shirt, jacket)
check("... and at frame 1 only the poke does", np.array_equal(L.poking(s1, u1), poke))
ran = run("layer_push_in", [shirt, jacket], jacket, armature=arm.name, use_range=True, frame_start=1, frame_end=5,
          gap_mm=GAP)
level, msg = last["message"] or ({""}, last["error"])
print("  ", msg)
check("Push In over the range runs and gives the frame back", ran == {"FINISHED"} and scene.frame_current == 1,
      last["error"])
scene.frame_set(5)
s5, u5 = layer_signed(shirt, jacket)
scene.frame_set(1)
r = stored(jacket)
check("at frame 5 the shirt is under the tightened jacket", not L.poking(s5, u5).any() and r["poking"] == 0
      and r["frames"] == "1-5", f"{L.poking(s5, u5).sum()} poking, {r}")
ran = run("layer_push_in", [shirt, jacket], jacket, armature=arm.name, move="OUTER", use_range=True, frame_start=1,
          frame_end=5)
check("Move: Outer on a jacket with shape keys is refused, by name", ran == {"CANCELLED"}
      and "Jacket has shape keys" in last["error"], last["error"])

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)

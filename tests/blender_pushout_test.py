"""Headless test of Push Out (blender/pushout.py) on an assembled character.

blender -b --factory-startup --python-exit-code 1 --python tests/blender_pushout_test.py -- <ArchetypeDNA folder> <out>

Garments are made from the body's mesh (single-user, key-free copies with no character tags), 0.5 mm out along its
normals, a named group of vertices 2 mm in, and bound with Bind to Body.
- At the displayed rest pose the dent's vertices end at least the gap above the skin, those beyond the falloff don't
  move, and the report finds nothing under the skin. A protected vertex stays put. One undo gives back two garments
  pushed together and the previous report; Adjust Last Operation with another gap pushes again. Two sides of a split
  seam stay together, and a separate piece follows the cloth under it.
- A mesh that can't be pushed is left out, by name, and the others are pushed: a mesh of the character, another
  modifier (one switched on by animation too), Preserve Volume, two Armatures, B-Bone segments, envelope multiply,
  shape keys, animated or driven positions or weights, a shared mesh, a driver that reads the mesh, the head rig of
  split skeletons. A Protect group that only some of the garments have protects those; one that none has is refused.
- What Blender makes follow the garment (another object's Shrinkwrap, an object parented to a vertex, Geometry Nodes
  taking its geometry) follows the push. The skin, the rig or a garment that follows it is found by the check after
  the write, at the frame shown or at a sampled one, and everything is given back; so is a skin or a garment that
  follows the report, and after any failure. A vertex measured under the skin, or no better, after the push gets its
  place back.
- 1 km from the origin, rounding refuses nothing. In centimetres, the rig scaled unevenly and the garment's object
  turned, at an unkeyed bent pose, the seeds clear the skin by the gap; a mirrored unbound garment too.
- Over a frame range, a sleeve over a bending elbow: a seed ends the gap above the skin at its bent frame, a
  Penetration Report over the range agrees with what Push Out stored, and a vertex that gets deeper at another frame
  is counted apart. The frame and an unkeyed pose on a subframe are given back, on success and on refusal. A collar
  inside the neck seam is pushed out while the seam is closed, and left alone over a range where the seam opens.
- A full-body garment (30k vertices) over ten frames: the skin is built once per frame.
- The report's colour layer is refreshed with its own Red At, a user's isn't; a crossing-only garment moves nothing.
- Crossing Faces: a square across the crown, its corners outside the skin, is pushed out until no face crosses it,
  unbound and bound; protected corners don't move, nor their copies along a split seam; with the option off,
  nothing moves; a protected vertex under the skin beside them; the faces sampled are those measured. Faces that
  cross only once the vertex pass moved the cloth are pushed out and said; faces the pushes make cross are counted
  apart, and faces left are counted by their reason. A round that leaves the faces deeper is given back, the passes
  that drop pushes count against the cap, and a square across the ear edgewise is left where it is, as such.
"""
import contextlib
import io
import math
import os
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind  # noqa: E402
from mfb.blender import penetration as PB  # noqa: E402
from mfb.blender import pushout as PO  # noqa: E402
from mfb.core import penetration as P  # noqa: E402
from mfb.core import pushout as U  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.ctx import window_override  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
fails = 0
GAP = 1.0
UNIT = 1.0                                              # scene units per metre (100 in centimetres)


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def build(name, **kw):
    global arm, body, head, scene
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name=name, blend_shapes=False,
                                   materials=False, **kw))
    arm = res["armatures"]["body"]
    body = bind.character_mesh(arm, "body")
    heads = [o for a in res["armatures"].values() for o in [bind.character_mesh(a, "head")] if o is not None]
    head = heads[0] if heads else None
    scene = bpy.context.scene
    return res


reset_scene()
mfb.register()
scan = scan_folder(folder)
arm = body = head = scene = None
build("P")
last = {"error": "", "message": None, "garments": None, "details": []}
_message = PO.MFB_OT_push_out._message


def spy(self, arm_, garments, *a):
    out_ = _message(self, arm_, garments, *a)
    last.update(message=out_[:2], details=out_[2], garments={g.name: g for g in garments})
    return out_


PO.MFB_OT_push_out._message = spy


def push(objs, armature=None, undo=False, **kw):
    """Run Push Out; undo: push an undo step, as a click in the interface does."""
    last.update(error="", message=None, garments=None, details=[])
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0] if objs else None):
        try:
            return bpy.ops.mfb.push_out("EXEC_DEFAULT", undo, armature=arm.name if armature is None else armature,
                                        **kw)
        except RuntimeError as e:
            last["error"] = str(e).strip().splitlines()[-1]
            print("   refused:", last["error"])
            return {"CANCELLED"}


def report_run(objs, **kw):
    arm.pop(PB.PROP_REPORT, None)
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0]):
        bpy.ops.mfb.penetration_report(armature=arm.name, **kw)
    return stored()


def stored() -> dict:
    return {k: (v.to_list() if hasattr(v, "to_list") else v) for k, v in arm[PB.PROP_REPORT].items()} \
        if PB.PROP_REPORT in arm else None


def mesh_points(obj) -> np.ndarray:
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def keep_only(obj, mask) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not mask[v.index]], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def skin_world(obj):
    """An object's evaluated points and unit vertex normals, in world space."""
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    n = len(me.vertices)
    co, nrm = np.empty(n * 3), np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nrm)
    ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    nrm = nrm.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
    if np.linalg.det(m[:3, :3]) < 0:
        nrm = -nrm
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def garment(name, keep, dent=None, out_m=0.0005, in_m=-0.002, matrix=None, source=None):
    """A garment from the body's mesh (a single-user copy, no shape keys, no vertex groups, no character tags), its
    vertices `out_m` out along the body's normals and those `dent` says `in_m`, only those `keep` says; its object
    at `matrix`. The dent's vertices go in a vertex group named Dent."""
    src = source or body
    pts, nrm = skin_world(src)
    me = src.data.copy()
    me.name = name
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    if me.shape_keys:
        obj.shape_key_clear()
    obj.vertex_groups.clear()
    M = np.array(matrix if matrix is not None else Matrix.Identity(4))
    obj.matrix_world = Matrix(M.tolist())
    in_dent = dent(pts) if dent is not None else np.zeros(len(pts), bool)
    world = pts + np.where(in_dent, in_m, out_m)[:, None] * nrm
    Mi = np.linalg.inv(M)
    me.vertices.foreach_set("co", (world @ Mi[:3, :3].T + Mi[:3, 3]).ravel())
    me.update()
    kept = keep(pts)
    keep_only(obj, kept)
    sel = np.flatnonzero(in_dent[kept])
    if len(sel):
        obj.vertex_groups.new(name="Dent").add(sel.tolist(), 1.0, "REPLACE")
    return obj


def bind_to(objs):
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0]):
        bpy.ops.mfb.bind_to_body(armature=arm.name)


def clearance(obj, skins=None):
    """Signed mm of a garment's vertices, as they show now."""
    surface = PB.SkinSurface(bpy.context, skins or [body, head])
    co, *_ = PB.evaluated(bpy.context, obj)
    return surface.signed(co)


def away(obj, seeds):
    """(V,) how far each vertex is from the nearest of the vertices `seeds`, in the mesh's units."""
    co = mesh_points(obj)
    return np.min([np.linalg.norm(co - co[s], axis=1) for s in seeds], axis=0)


def ids_of(g):
    """The vertices that were under the skin and free to move, in the order of their statuses."""
    return np.flatnonzero(g.seed)


def put(obj, co) -> None:
    obj.data.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    obj.data.update()


def said(text) -> bool:
    return any(text in d for d in last["details"])


def bone_world(name: str) -> np.ndarray:
    bpy.context.view_layer.update()
    return np.array(arm.matrix_world @ arm.pose.bones[name].head)


def near(point, radius):
    return lambda p: np.linalg.norm(p - point, axis=1) < radius


rest_pts, _ = skin_world(body)


def middle(z0, z1):
    """A point of the body's skin, in the middle (x = 0), between heights z0 and z1: the one with the least y."""
    band = (np.abs(rest_pts[:, 0]) < 0.03) & (rest_pts[:, 2] > z0) & (rest_pts[:, 2] < z1)
    return rest_pts[band][np.argmin(rest_pts[band][:, 1])]


chest = middle(1.25, 1.35)
check("the chest is found", 1.25 < chest[2] < 1.35, str(chest.round(3)))

# --- refusals before anything: nothing selected, the skin itself, an unknown rig
check("nothing selected is refused", push([]) == {"CANCELLED"} and "Select the garments" in last["error"])
check("the body itself is the skin, not a garment", push([body]) == {"CANCELLED"}
      and "is the character's skin" in last["error"], last["error"])

# --- a dent in the chest, at the displayed rest pose
vest = garment("Vest", near(chest, 0.15), dent=near(chest, 0.025))
bind_to([vest])
check("the vest is bound to the rig", vest.parent == arm and [m.type for m in vest.modifiers] == ["ARMATURE"])
dent = np.flatnonzero([any(g.group == vest.vertex_groups["Dent"].index for g in v.groups)
                       for v in vest.data.vertices])
s0, a0 = clearance(vest)
under0 = P.under(s0, a0)
check("the dent is 2 mm under the skin, the rest 0.5 mm above", under0[dent].all() and under0.sum() == len(dent)
      and abs(np.median(s0[dent]) + 2.0) < 0.05, f"{under0.sum()} under of {len(s0)}, dent {len(dent)}")
co0 = mesh_points(vest)
belly = middle(0.95, 1.05)
belt = garment("Belt", near(belly, 0.1), dent=near(belly, 0.02))       # a second garment, pushed with the vest
bind_to([belt])
belt_co = mesh_points(belt).copy()
report_run([vest], colours=False)
before_report = stored()
bpy.ops.ed.undo_push(message="before Push Out")
ran = push([vest, belt], gap_mm=GAP, falloff_mm=20.0, undo=True)
level, msg = last["message"] or ({""}, last["error"])
print("  ", msg)
s1, a1 = clearance(vest)
far = away(vest, dent) > 0.0201
check("Push Out at the rest pose runs", ran == {"FINISHED"}, last["error"])
check("every seed is at least the gap above the skin, within 0.05 mm", (s1[dent] >= GAP - 0.05).all(),
      f"lowest {s1[dent].min():.3f} mm")
check("vertices beyond the falloff (20 mm) keep their coordinates", np.array_equal(mesh_points(vest)[far],
      co0[far]) and far.sum() > 100, f"{far.sum()} far")
moves = np.linalg.norm(mesh_points(vest) - co0, axis=1) * 1000
ring = (away(vest, dent) > 0) & (away(vest, dent) < 0.012)
check("the cloth around moved too, less than the seeds", (moves[ring] > 0.5).all() and ring.sum() > 5
      and moves[ring].max() < moves[dent].max(), f"{moves[ring].min():.2f} to {moves[ring].max():.2f} mm")
r = stored()
check("the report on the armature is rebuilt: nothing under the skin", r is not None and r["under"] == 0
      and "worst_vertex" not in r and r["garments"] == "Vest, Belt", str(r))
check("the status bar says how many were pushed out and that none is left, in one short line",
      msg == f"Pushed out {sum(len(ids_of(x)) for x in last['garments'].values())} vertices under the skin, none is "
      "under it now" and level == {"INFO"}, msg)
g = last["garments"]["Vest"]
check("the Info log gives the largest move, the dent's: 3 mm or a little more", len(last["details"]) == 1
      and 2.9 < float(last["details"][0].split("by up to ")[1].split(" mm")[0]) < 4.0, str(last["details"]))
check("each seed cleared the gap", (g.status == U.CLEARED).all(), str(np.bincount(g.status, minlength=4)))
check("the belt moved too", not np.array_equal(mesh_points(belt), belt_co))

# --- one undo gives back the garment and the previous report
names = (arm.name, body.name, head.name)
with bpy.context.temp_override(**window_override()):
    bpy.ops.ed.undo()
vest, belt = bpy.data.objects["Vest"], bpy.data.objects["Belt"]
arm, body, head = (bpy.data.objects[n] for n in names)
scene = bpy.context.scene
check("one undo gives back both garments", np.array_equal(mesh_points(vest), co0)
      and np.array_equal(mesh_points(belt), belt_co))
check("... and the previous report", stored() == before_report, f"{stored()} vs {before_report}")

# --- a protected vertex never moves, neither as a seed nor as a neighbour
prot = vest.vertex_groups.new(name="Keep")
held = [int(dent[0]), int(np.argmin(np.where(np.isin(np.arange(len(co0)), dent), np.inf, away(vest, dent))))]
prot.add(held, 0.5, "REPLACE")
push([vest], gap_mm=GAP, protect="Keep")
moved = np.linalg.norm(mesh_points(vest) - co0, axis=1) > 0
check("protected: a seed and a neighbour in the Keep group stay put, the others move", not moved[held].any()
      and moved[dent[1:]].all(), last["error"] or str(moved[held]))
level, msg = last["message"]
check("... the protected seed is reported still under", "1 still under it" in msg and said("1 protected"),
      f"{msg} {last['details']}")
put(vest, co0)
prot.add(dent.tolist(), 1.0, "REPLACE")
push([vest], gap_mm=GAP, protect="Keep")
level, msg = last["message"]
check("every vertex under the skin protected: nothing moves, and the message says why",
      np.array_equal(mesh_points(vest), co0) and msg.startswith(
      f"Nothing pushed: {len(dent)} vertices under the skin, protected"), msg)
vest.vertex_groups.remove(prot)

# --- a mesh of the character selected with a garment is left alone, the garment pushed
lod1 = next((o for o in arm.children if o.type == "MESH" and bind._is_character_mesh(o) and o not in (body, head)),
            None)
lod1_co = mesh_points(lod1).copy()
push([vest, lod1], gap_mm=GAP)
level, msg = last["message"] or ("", last["error"])
check(f"a character mesh ({lod1.name}) selected with a garment: left alone, the garment pushed",
      np.array_equal(mesh_points(lod1), lod1_co) and not np.array_equal(mesh_points(vest), co0)
      and f"Left out: {lod1.name}" in msg and said("is a mesh of a character, left alone"), msg)
put(vest, co0)

# --- a failure while making the final message: everything given back
report_run([vest], colours=True)
rep, cols = stored(), np.empty(len(vest.data.vertices) * 4, np.float32)
P.owned_colours(vest.data).data.foreach_get("color", cols)


def broken(*a):
    raise RuntimeError("message broke")


PO.MFB_OT_push_out._message = broken
with contextlib.redirect_stderr(io.StringIO()):
    ran = push([vest], gap_mm=GAP)
PO.MFB_OT_push_out._message = spy
now_cols = np.empty_like(cols)
P.owned_colours(vest.data).data.foreach_get("color", now_cols)
check("a failure making the status message: the garment, the report and its colours are given back",
      ran == {"CANCELLED"} and np.array_equal(mesh_points(vest), co0) and stored() == rep
      and np.array_equal(now_cols, cols), last["error"])
report_run([vest], colours=False)

# --- far from the origin (the character 1 km off): rounding doesn't refuse it, and what is said is what is measured
arm.location.x += 1000.0
bpy.context.view_layer.update()
ran = push([vest], gap_mm=GAP)
g = last["garments"]["Vest"] if last["garments"] else None
s, a = clearance(vest)
if g is not None:
    ids = ids_of(g)
    measured = np.where(s[ids] >= GAP - U.TOL_MM, U.CLEARED, np.where(s[ids] >= -P.UNDER_MM, U.SHORT, U.UNDER))
    measured[~g.moved[ids]] = U.SKIPPED
check("1 km from the origin: pushed out, not refused for float rounding", ran == {"FINISHED"}, last["error"])
check("... no vertex newly under the skin, and each seed's status is its new measurement",
      g is not None and not (P.under(s, a) & ~g.under_before).any() and np.array_equal(measured, g.status),
      str(np.bincount(g.status, minlength=4)) if g is not None else "")
check("... and every seed that moved is better than where it started", g is not None
      and (s[ids][g.moved[ids]] > g.frames[0]["signed"][ids][g.moved[ids]]).all())
arm.location.x -= 1000.0
bpy.context.view_layer.update()
put(vest, co0)
check("a rig scaled down uniformly is invertible; a flat one isn't", PO._invertible(np.diag([5e-5] * 3 + [1.0]))
      and not PO._invertible(np.diag([1.0, 1.0, 0.0, 1.0])))

# --- refusals, nothing changed

# --- the Adjust Last Operation panel: `ed.undo_redo` is what it runs when an option changes there
for o in bpy.context.selected_objects:
    o.select_set(False)
vest.select_set(True)
bpy.context.view_layer.objects.active = vest
bpy.ops.ed.undo_push(message="Select")                    # as a click does: the redo starts from there
ran = push([vest], gap_mm=GAP, falloff_mm=15.0, undo=True)
once = mesh_points(vest).copy()
op = bpy.context.window_manager.operators[-1]
check("the operator is kept for Adjust Last Operation, with its options", op.bl_idname == "MFB_OT_push_out"
      and op.properties.falloff_mm == 15.0 and op.properties.armature == arm.name)
op.properties.gap_mm = 2.0
with bpy.context.temp_override(**window_override()):
    ran = bpy.ops.ed.undo_redo()
vest, belt = bpy.data.objects["Vest"], bpy.data.objects["Belt"]
arm, body, head = (bpy.data.objects[n] for n in names)
scene = bpy.context.scene
s, a = clearance(vest)
moves = np.linalg.norm(mesh_points(vest) - co0, axis=1) * 1000
check("Gap changed to 2 mm there: undone, and run again from the garment as it was, with the same falloff",
      ran == {"FINISHED"} and (s[dent] >= 1.95).all() and not np.array_equal(mesh_points(vest), once)
      and (moves[dent] > 3.9).all() and not moves[away(vest, dent) > 0.0155].any(), f"lowest {s[dent].min():.3f} mm")
put(vest, co0)

# --- a garment with split seams and a separate piece: no crack, and the piece follows the cloth under it
shirt = garment("Shirt", near(chest, 0.12), dent=near(chest, 0.03))
bm = bmesh.new()
bm.from_mesh(shirt.data)
bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if not e.is_boundary and (e.verts[0].co.x > chest[0]) !=
                                 (e.verts[1].co.x > chest[0]) or not e.is_boundary and e.index % 7 == 0])
patch = [f for f in bm.faces if (f.calc_center_median() - Vector(chest)).length < 0.02]
made = bmesh.ops.duplicate(bm, geom=patch + list({v for f in patch for v in f.verts})
                           + list({e for f in patch for e in f.edges}))["geom"]
pocket = {v for v in made if isinstance(v, bmesh.types.BMVert)}
for v in pocket:
    v.co += v.normal * 0.0003                             # 0.3 mm over the cloth
bm.verts.index_update()
pocket = np.array(sorted(v.index for v in pocket))
bm.to_mesh(shirt.data)
bm.free()
shirt.data.update()
bind_to([shirt])
shirt_co = mesh_points(shirt).copy()
_, same, n_same = np.unique(shirt_co, axis=0, return_inverse=True, return_counts=True)
same = same.ravel()
check("the shirt has split seams and a separate piece over it", (n_same > 1).sum() > 20 and len(pocket) > 10,
      f"{(n_same > 1).sum()} split places, {len(pocket)} vertices in the piece")
push([shirt], gap_mm=GAP)
now = mesh_points(shirt)
width = max(float(np.ptp(now[same == k], axis=0).max()) for k in np.flatnonzero(n_same > 1))
check("split seams: vertices at one place stay at one place", width == 0.0 and (now != shirt_co).any(),
      f"{width * 1000:.4f} mm")
cloth_ids = np.setdiff1d(np.arange(len(now)), pocket)
under_it = np.array([cloth_ids[np.argmin(np.linalg.norm(shirt_co[cloth_ids] - shirt_co[v], axis=1))] for v in pocket])
diff = np.linalg.norm((now - shirt_co)[pocket] - (now - shirt_co)[under_it], axis=1) * 1000
s, a = clearance(shirt)
check("a separate piece moves as the cloth under it does, and stays over it", diff.max() < 0.15
      and (s[pocket] > s[under_it]).all() and not P.under(s, a).any()
      and np.linalg.norm((now - shirt_co)[pocket], axis=1).min() > 0.001, f"at most {diff.max():.3f} mm apart")
bpy.data.objects.remove(shirt)

# --- refusals, nothing changed


def refused(label, objs, want, **kw):
    pts = [mesh_points(o).copy() for o in objs]
    rep = stored()
    ran_ = push(objs, gap_mm=GAP, **kw)
    same = all(np.array_equal(mesh_points(o), p) for o, p in zip(objs, pts)) and stored() == rep
    check(f"refused, nothing changed: {label}", ran_ == {"CANCELLED"} and want in last["error"] and same,
          last["error"])


sub = vest.modifiers.new("Sub", "SUBSURF")
refused("Subdivision after the Armature", [vest], "Sub (Subsurf)")
check("... saying that, with it off, what is rendered can still go under the skin",
      "With Subdivision off" in last["error"] and "can still go under" in last["error"], last["error"])
sub.show_viewport = False
check("a modifier off in the viewport is ignored, and the Info log says what is rendered isn't what was pushed",
      push([vest], gap_mm=GAP) == {"FINISHED"} and said("Vest's Subdivision, off in the viewport, shows in renders"),
      last["error"] or str(last["details"]))
put(vest, co0)
sub.keyframe_insert("show_viewport", frame=1)
sub.show_viewport = True
sub.keyframe_insert("show_viewport", frame=3)
sub.show_viewport = False
scene.frame_set(1)
refused("a modifier switched on by animation within the range", [vest], "at frame 3", use_range=True,
        frame_start=1, frame_end=3)
check("... and the frame is given back", scene.frame_current == 1 and not sub.show_viewport)
vest.animation_data_clear()
vest.modifiers.remove(sub)
mod = vest.modifiers[0]
mod.use_deform_preserve_volume = True
refused("Preserve Volume", [vest], "Preserve Volume")
mod.use_deform_preserve_volume = False
second = vest.modifiers.new("Armature.001", "ARMATURE")
second.object = arm
refused("two Armatures", [vest], "Armature.001")
vest.modifiers.remove(second)
spine = next(n for n in ("spine_05", "spine_04", "spine_03") if n in vest.vertex_groups)
bone = arm.data.bones[spine]
bone.bbone_segments = 4
refused("a deforming bone with B-Bone segments", [vest], spine)
bone.bbone_segments = 1
bone.keyframe_insert("bbone_segments", frame=1)
bone.bbone_segments = 4
bone.keyframe_insert("bbone_segments", frame=5)
scene.frame_set(5)
refused("B-Bone segments at the displayed frame, outside the range", [vest], spine, use_range=True, frame_start=1,
        frame_end=1)
check("... the displayed frame is given back", scene.frame_current == 5)
arm.data.animation_data_clear()
bone.bbone_segments = 1
scene.frame_set(1)
bone.use_envelope_multiply = True
refused("a deforming bone with envelope multiply", [vest], spine)
bone.use_envelope_multiply = False
vest.shape_key_add(name="Basis")
refused("shape keys", [vest], "shape keys")
vest.shape_key_clear()
vest.data.vertices[0].keyframe_insert("co", frame=1)
refused("an animated vertex position", [vest], "animated or driven")
vest.data.animation_data_clear()
vest.data.keyframe_insert('attributes["position"].data[0].vector', frame=1)
refused("an animated position attribute", [vest], "animated or driven")
vest.data.animation_data_clear()
vest.data.driver_add('attributes["position"].data[0].vector', 2)
bpy.context.view_layer.update()
driven, rep = mesh_points(vest).copy(), stored()           # the driver itself moves vertex 0
check("refused, nothing changed: a driven position attribute", push([vest], gap_mm=GAP) == {"CANCELLED"}
      and "animated or driven" in last["error"] and np.array_equal(mesh_points(vest), driven) and stored() == rep,
      last["error"])
vest.data.animation_data_clear()
put(vest, co0)
vest.data.attributes.active = vest.data.attributes["position"]
vest.data.keyframe_insert("attributes.active.data[0].vector", frame=1)
refused("an animated position attribute, as the active attribute", [vest], "animated or driven")
vest.data.animation_data_clear()
keep = vest.vertex_groups.new(name="Keep")               # protected at frame 2 only
keep.add([int(dent[0])], 0.0, "REPLACE")
w = next(g_ for g_ in vest.data.vertices[int(dent[0])].groups if g_.group == keep.index)
for f, weight in ((1, 0.0), (2, 1.0)):
    w.weight = weight
    w.keyframe_insert("weight", frame=f)
scene.frame_set(1)
refused("an animated weight (here of the Protect group)", [vest], "weights are animated or driven", protect="Keep",
        use_range=True, frame_start=1, frame_end=2)
vest.data.animation_data_clear()
vest.vertex_groups.remove(keep)

# --- an animated attribute that isn't the positions is left alone: pushed, its animation kept
heat = vest.data.attributes.new("heat", "FLOAT", "POINT")
vest.data.keyframe_insert('attributes["heat"].data[0].value', frame=1)
ran = push([vest], gap_mm=GAP)
paths = [fc.data_path for fc in PB._fcurves(vest.data.animation_data.action,
                                            getattr(vest.data.animation_data, "action_slot", None))]
check("a keyed attribute other than the positions: pushed out, its animation kept", ran == {"FINISHED"}
      and paths == ['attributes["heat"].data[0].value'], last["error"] or str(paths))
vest.data.animation_data_clear()
vest.data.attributes.remove(vest.data.attributes["heat"])
put(vest, co0)

# --- a driver with a variable on the garment's mesh is refused up front; one on its object's transform is fine
report_run([vest], colours=False)
rep = stored()
other = bpy.data.objects.new("Reader", None)
scene.collection.objects.link(other)
fc = other.driver_add("location", 0)
fc.driver.expression = "var"
v = fc.driver.variables.new()
for label, id_type, target, path, want in (
        ("the mesh's vertices", "MESH", vest.data, f"vertices[{int(dent[0])}].co[2]", {"CANCELLED"}),
        ("the object's mesh", "OBJECT", vest, f"data.vertices[{int(dent[0])}].co[2]", {"CANCELLED"}),
        ("the object's dimensions", "OBJECT", vest, "dimensions[2]", {"CANCELLED"}),
        ("its mesh through its original", "OBJECT", vest, "original.data.vertices[0].co[2]", {"CANCELLED"}),
        ("the object's location", "OBJECT", vest, "location[2]", {"FINISHED"}),
        ("the object's visibility", "OBJECT", vest, "hide_render", {"FINISHED"})):
    v.targets[0].id_type = id_type
    v.targets[0].id = target
    v.targets[0].data_path = path
    bpy.context.view_layer.update()
    ran = push([vest], gap_mm=GAP)
    ok = ran == want and (ran == {"FINISHED"} or "is read by a driver on Reader (location)" in last["error"]
                          and np.array_equal(mesh_points(vest), co0) and stored() == rep)
    check(f"a driver reading {label}: {'refused, naming it' if want == {'CANCELLED'} else 'pushed out'}", ok,
          last["error"])
    put(vest, co0)
    report_run([vest], colours=False)
v.targets[0].data_path = "dimensions[2]"
fc.mute = True
check("... a muted one: pushed out", push([vest], gap_mm=GAP) == {"FINISHED"}, last["error"])
put(vest, co0)
bpy.data.objects.remove(other)
report_run([vest], colours=False)
rep = stored()

# --- what Blender makes follow the garment's vertices follows the push, as it follows any edit of the mesh: nothing
# is refused for it, and the report stored is what a fresh one measures


def followed(label, where):
    """Push the vest with a follower in place (`where()`: what the follower shows now): Push Out finishes, the
    follower shows elsewhere, the report stored is what a fresh Penetration Report measures, and the follower comes
    back with the vest's vertices. Returns the report to go on from."""
    bpy.context.view_layer.update()
    before = where()
    ran = push([vest], gap_mm=GAP)
    bpy.context.view_layer.update()
    after, pushed = where(), stored()
    fresh = report_run([vest], colours=False)
    put(vest, co0)
    bpy.context.view_layer.update()
    moved = float(np.abs(after - before).max()) * 1000 if after.shape == before.shape else -1.0
    check(f"{label}: pushed out, it follows, the report is what a fresh one measures, and it comes back with the vest",
          ran == {"FINISHED"} and moved > 0.1 and pushed == fresh and pushed["under"] == 0
          and np.array_equal(where(), before), last["error"] or f"moved {moved:.3f} mm, {pushed}")
    return report_run([vest], colours=False)


tri = bpy.data.meshes.new("Reader")                      # a triangle 1 cm in front of the dent
tri.from_pydata([tuple(q) for q in PB.evaluated(bpy.context, vest)[0][dent[:3]] + (0.0, -0.01, 0.0)], [], [(0, 1, 2)])
other = bpy.data.objects.new("Reader", tri)
scene.collection.objects.link(other)
wrap = other.modifiers.new("Wrap", "SHRINKWRAP")
wrap.target = vest
rep = followed("another object's Shrinkwrap on the garment", lambda: PB.evaluated(bpy.context, other)[0])
other.modifiers.remove(wrap)
other.parent, other.parent_type = vest, "VERTEX"
other.parent_vertices[0] = int(dent[0])
rep = followed("an object parented to one of its vertices", lambda: np.array(
    other.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation))
other.parent_type = "OBJECT"
other.parent = None
tree = bpy.data.node_groups.new("Takes", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
info, group_out = tree.nodes.new("GeometryNodeObjectInfo"), tree.nodes.new("NodeGroupOutput")
info.inputs["Object"].default_value = vest
info.transform_space = "RELATIVE"
tree.links.new(info.outputs["Geometry"], group_out.inputs[0])
gn = other.modifiers.new("Nodes", "NODES")
gn.node_group = tree
rep = followed("another object's Geometry Nodes taking its geometry", lambda: PB.evaluated(bpy.context, other)[0])
other.modifiers.remove(gn)
bpy.data.node_groups.remove(tree)
bpy.data.objects.remove(other)
report_run([vest], colours=False)
rep = stored()

# --- the check after the write: the skin, the rig or a garment that follows what is written doesn't show as it was
# measured, at the frame shown or at a sampled one, and everything is given back


def follow(pin_, owner, path, index, scale=1.0):
    """Drive owner's `path` (element `index`) by how far the object `pin_` is from where it is now."""
    here = pin_.matrix_world.translation.copy()
    base = owner.path_resolve(path)[index]
    fc_ = owner.driver_add(path, index)
    for axis in "xyz":
        var = fc_.driver.variables.new()
        var.name, var.type = f"p{axis}", "TRANSFORMS"
        var.targets[0].id = pin_
        var.targets[0].transform_type = f"LOC_{axis.upper()}"
        var.targets[0].transform_space = "WORLD_SPACE"
    fc_.driver.expression = (f"{base!r} + {scale} * (abs(px - {here.x!r}) + abs(py - {here.y!r}) "
                             f"+ abs(pz - {here.z!r}))")
    bpy.context.view_layer.update()


def given_back(label, objs, want, as_was, **kw):
    pts, was = [mesh_points(o).copy() for o in objs], stored()
    ran_ = push(objs, gap_mm=GAP, **kw)
    check(f"{label}: refused, all as it was", ran_ == {"CANCELLED"} and want in last["error"]
          and "Nothing was changed" in last["error"] and stored() == was and as_was()
          and all(np.array_equal(mesh_points(o), p) for o, p in zip(objs, pts)), last["error"])


pin = bpy.data.objects.new("Pin", None)                   # an empty parented to a vertex of the dent
scene.collection.objects.link(pin)
pin.parent, pin.parent_type = vest, "VERTEX"
pin.parent_vertices[0] = int(dent[0])
bpy.context.view_layer.update()
loc = body.matrix_world.translation.copy()
still = lambda: (body.matrix_world.translation - loc).length < 1e-9      # noqa: E731
x0 = body.location.x
follow(pin, body, "location", 0)
given_back("the skin following a vertex of the garment", [vest], "the skin or the rig changes", still)
given_back("... over frames 2-3, shown at frame 1", [vest], "the skin or the rig changes at frame 2", still,
           use_range=True, frame_start=2, frame_end=3)
body.driver_remove("location", 0)
body.location.x = x0
loose = garment("Loose", near(chest, 0.08), dent=near(chest, 0.02))      # unbound: the rig can follow it
ldent = np.flatnonzero([len(v.groups) > 0 for v in loose.data.vertices])
pin.parent = loose
pin.parent_vertices[0] = int(ldent[0])
bpy.context.view_layer.update()
pose = np.array(arm.pose.bones["spine_04"].matrix)
follow(pin, arm, 'pose.bones["spine_04"].location', 0)
given_back("a bone of the rig following it", [loose], "the skin or the rig changes",
           lambda: np.allclose(np.array(arm.pose.bones["spine_04"].matrix), pose, atol=1e-9))
arm.driver_remove('pose.bones["spine_04"].location', 0)
arm.pose.bones["spine_04"].location = (0, 0, 0)
bpy.context.view_layer.update()
follow(pin, vest, "location", 0)                           # one garment moves as the other is pushed
given_back("a garment following another one's vertex", [vest, loose], "Vest doesn't show where Push Out put it",
           lambda: abs(vest.location.x) < 1e-9)
vest.driver_remove("location", 0)
vest.location.x = 0.0
bpy.data.objects.remove(pin)
bpy.data.objects.remove(loose)
fc = body.driver_add("location", 0)                       # the skin following the report Push Out writes
v = fc.driver.variables.new()
v.targets[0].id = arm
v.targets[0].data_path = f'["{PB.PROP_REPORT}"]["under"]'
fc.driver.expression = f"{x0!r} + var * 0.0001"
arm.update_tag()
bpy.context.view_layer.update()
loc = body.matrix_world.translation.copy()
given_back("the skin following the Penetration Report", [vest], "the skin or the rig changes", still)
fc.driver.expression = f"{x0!r} + (var * 0.0001 if frame == 3 else 0.0)"
bpy.context.view_layer.update()
loc = body.matrix_world.translation.copy()
given_back("... at frame 3 only, pushed over frames 2-3 from frame 1", [vest], "the skin or the rig changes at frame 3",
           still, use_range=True, frame_start=2, frame_end=3)
body.driver_remove("location", 0)
body.location.x = x0
fc = vest.driver_add("location", 0)                       # the garment following it
v = fc.driver.variables.new()
v.targets[0].id = arm
v.targets[0].data_path = f'["{PB.PROP_REPORT}"]["under"]'
fc.driver.expression = "var * 0.0001"
arm.update_tag()
bpy.context.view_layer.update()
at_first = float(vest.matrix_world.translation.x)
stays = lambda: abs(vest.matrix_world.translation.x - at_first) < 1e-9      # noqa: E731
given_back("the garment following it", [vest], "Vest moves as the Penetration Report is written", stays)
fc.driver.expression = "var * 0.0001 if frame == 2 else 0.0"
scene.frame_set(2)
at_first = float(vest.matrix_world.translation.x)
given_back("... at the frame shown only (frame 2, pushed over frames 1-1)", [vest],
           "Vest moves as the Penetration Report is written", stays, use_range=True, frame_start=1, frame_end=1)
check("... the frame shown is given back", scene.frame_current == 2)
scene.frame_set(1)
vest.driver_remove("location", 0)
vest.location.x = 0.0
fc = body.driver_add("hide_render")                       # the skin hidden in renders by it
v = fc.driver.variables.new()
v.targets[0].id = arm
v.targets[0].data_path = f'["{PB.PROP_REPORT}"]["under"]'
fc.driver.expression = "var == 0"
arm.update_tag()
bpy.context.view_layer.update()
given_back("the skin hidden in renders by the report", [vest], "the skin or the rig changes",
           lambda: not body.hide_render)
body.driver_remove("hide_render")
body.hide_render = False
bpy.context.view_layer.update()

# --- what `solve` promises is held to what is measured (far from the origin, rounding can tell them apart)
real_solve, passes = U.solve, []
near_dent = int(np.argmin(np.where(np.isin(np.arange(len(co0)), dent), np.inf, away(vest, dent))))


def wrong_once(co, edges, shown_, seed_, frame_, fixed, *a_):
    """The moves, the first time with a neighbour of the dent pushed 2 mm into the skin."""
    m_ = real_solve(co, edges, shown_, seed_, frame_, fixed, *a_)
    passes.append(bool(fixed[near_dent]))
    if len(passes) == 1:
        m_[near_dent] = -0.002 * shown_[0].normals[near_dent]
        m_ = U.storable(co, m_)
    return m_


U.solve = wrong_once
ran = push([vest], gap_mm=GAP)
U.solve = real_solve
check("a neighbour measured under the skin after the push gets its place back, and the rest is made again",
      ran == {"FINISHED"} and passes == [False, True] and np.array_equal(mesh_points(vest)[near_dent], co0[near_dent])
      and not P.under(*clearance(vest)).any() and (clearance(vest)[0][dent] >= GAP - 0.05).all(),
      f"{passes} {last['error']}")
put(vest, co0)


class Built:
    """A stand-in for a SkinSurface that counts how often it is made."""
    made, ready = 0, False

    def use(self):
        self.made, self.ready = self.made + (not self.ready), True

    def forget(self):
        self.ready = False


skin = PO._Skin(None, None, [], list(range(PO.KEEP_BUILT + 8)))
skin.surfaces = [Built() for _ in skin.frames]
most = 0
for _ in range(3):
    for fi in range(len(skin.frames)):
        skin[fi].use()
        most = max(most, sum(b.ready for b in skin.surfaces))
check(f"over more than {PO.KEEP_BUILT} frames: the first {PO.KEEP_BUILT} skins are made once, the others at each "
      "pass, and no more than one of those is held", [b.made for b in skin.surfaces] == [1] * PO.KEEP_BUILT + [3] * 8
      and most == PO.KEEP_BUILT + 1, f"{most} at once")
report_run([vest], colours=False)
rep = stored()

keyed = bpy.data.objects.new("Keyed", None)               # a keyed matrix element, changed without a key since
scene.collection.objects.link(keyed)
keyed.parent = arm
keyed.matrix_parent_inverse = Matrix.Translation((0.003, 0.0, 0.0))
keyed.keyframe_insert("matrix_parent_inverse", index=12, frame=1)
scene.frame_set(3)
keyed.matrix_parent_inverse[0][3] = 0.007
held = [(i, path, index, value) for i, path, index, value in PB.animated_values() if i == keyed]
keyed.matrix_parent_inverse[0][3] = 0.003                 # what a change of frame leaves, on a refusal as on success
PB.write_back(held)
check("a keyed matrix element changed without a key is written back as it was held (what a refusal restores)",
      abs(keyed.matrix_parent_inverse[0][3] - 0.007) < 1e-9
      and [tuple(r) for r in keyed.matrix_parent_inverse] == [tuple(r) for r in Matrix.Translation((0.007, 0, 0))],
      str(keyed.matrix_parent_inverse[0][3]))
ran = push([vest], gap_mm=GAP, use_range=True, frame_start=1, frame_end=2)
check("an unkeyed change of a keyed matrix element (a parent inverse's X) at the frame shown is kept over a range",
      ran == {"FINISHED"} and scene.frame_current == 3 and len(held) == 1 and held[0][2] == 12
      and abs(held[0][3] - 0.007) < 1e-9 and abs(keyed.matrix_parent_inverse[0][3] - 0.007) < 1e-9,
      f"{held} {keyed.matrix_parent_inverse[0][3]:.4f} {last['error']}")
scene.frame_set(1)
bpy.data.objects.remove(keyed)
put(vest, co0)

# --- several garments: one that can't be pushed is left out, by name, and the others are pushed
twin = bpy.data.objects.new("Twin", vest.data)
scene.collection.objects.link(twin)
refused("a mesh shared with another object", [vest], "shares its mesh")
bpy.data.objects.remove(twin)
refused("a Protect group no garment has", [vest, belt], "no Nope vertex group", protect="Nope")
keep = vest.vertex_groups.new(name="Keep")
keep.add([int(dent[0])], 1.0, "REPLACE")
put(belt, belt_co)
ran = push([vest, belt], gap_mm=GAP, protect="Keep")
level, msg = last["message"] or ("", last["error"])
check("a Protect group only one of two garments has: it holds its vertices there, the other is pushed whole",
      ran == {"FINISHED"} and np.array_equal(mesh_points(vest)[dent[0]], co0[dent[0]])
      and (mesh_points(vest)[dent[1:]] != co0[dent[1:]]).any(1).all() and not P.under(*clearance(belt)).any()
      and said("Belt: no Keep vertex group"), f"{msg} {last['details']}")
put(vest, co0)
put(belt, belt_co)
mod = vest.modifiers.new("Solid", "SOLIDIFY")
ran = push([vest, belt], gap_mm=GAP, protect="Keep")
check("... and when the one that has it can't be pushed, the other still is", ran == {"FINISHED"}
      and "Left out: Vest" in last["message"][1] and np.array_equal(mesh_points(vest), co0)
      and not P.under(*clearance(belt)).any(), last["error"])
vest.modifiers.remove(mod)
vest.vertex_groups.remove(keep)
put(belt, belt_co)
loose = garment("Loose", near(chest + np.array([0, 0, -0.3]), 0.05), dent=near(chest + np.array([0, 0, -0.3]), 0.01))
loose.modifiers.new("Smooth", "SMOOTH")
loose_co = mesh_points(loose).copy()
ran = push([vest, loose], gap_mm=GAP)
level, msg = last["message"] or ("", last["error"])
check("a garment that can't be pushed selected with one that can: left out, named in the status bar and why in the "
      "Info log, the other pushed", ran == {"FINISHED"} and level == {"WARNING"} and "Left out: Loose" in msg
      and said("Loose has Smooth (Smooth) on in the viewport") and np.array_equal(mesh_points(loose), loose_co)
      and not P.under(*clearance(vest)).any() and stored()["garments"] == "Vest", f"{msg} {last['details']}")
check("... the status bar stays short", len(msg) < 120, f"{len(msg)} characters")
put(vest, co0)
loose.modifiers["Smooth"].show_viewport = False
loose.modifiers["Smooth"].keyframe_insert("show_viewport", frame=1)
vest.modifiers[0].show_viewport = True
ran = push([vest, loose], gap_mm=GAP, use_range=True, frame_start=1, frame_end=2)
check("... over a range where it has no Armature: the same", ran == {"FINISHED"} and "Left out: Loose" in
      last["message"][1] and said("Loose has no Armature modifier on"), last["error"])
loose.animation_data_clear()
loose.modifiers.clear()
put(vest, co0)
refused("an unbound garment over a frame range", [loose], "no Armature modifier", use_range=True, frame_start=1,
        frame_end=2)
check("an unbound garment as it shows: pushed out", push([loose], gap_mm=GAP) == {"FINISHED"}
      and (clearance(loose)[0][P.under(*clearance(loose))].size == 0), last["error"])

# --- a failure after the meshes are written: everything given back
loose_co = mesh_points(loose).copy()
for o in (vest, loose):
    report_run([o], colours=True)                         # each carries the report's colour layer
cols_before = {}
for o in (vest, loose):
    a = P.owned_colours(o.data)
    cols_before[o.name] = np.empty(len(a.data) * 4, np.float32)
    a.data.foreach_get("color", cols_before[o.name])
loose.data.vertices.foreach_set("co", (loose_co + np.array([0, 0.003, 0])).astype(np.float32).ravel())   # in again
loose.data.update()
loose_in = mesh_points(loose).copy()
rep = stored()
calls = [0]
_refresh = PO._refresh


def failing(obj, *a):
    calls[0] += 1
    if calls[0] == 2:
        raise RuntimeError("forced")
    return _refresh(obj, *a)


PO._refresh = failing
with contextlib.redirect_stderr(io.StringIO()) as trace:      # the traceback Push Out prints for an unknown error
    ran = push([vest, loose], gap_mm=GAP)
PO._refresh = _refresh
cols_now = {}
for o in (vest, loose):
    a = P.owned_colours(o.data)
    cols_now[o.name] = np.empty(len(a.data) * 4, np.float32)
    a.data.foreach_get("color", cols_now[o.name])
check("a failure refreshing the second garment's colours: refused", ran == {"CANCELLED"}
      and "forced" in last["error"] and calls[0] == 2 and "forced" in trace.getvalue(), last["error"])
check("... every garment, the report and the colour layers are given back",
      np.array_equal(mesh_points(vest), co0) and np.array_equal(mesh_points(loose), loose_in) and stored() == rep
      and all(np.array_equal(cols_now[k], cols_before[k]) for k in cols_now))

# --- the report's colour layer is refreshed, a user's of the same name isn't
put(vest, co0)
report_run([vest], colours=False)                       # the report's layer gone, a user's takes its name
user = vest.data.color_attributes.new(P.COLOUR_ATTR, "FLOAT_COLOR", "POINT")
user_cols = np.random.default_rng(1).random(len(user.data) * 4).astype(np.float32)
user.data.foreach_set("color", user_cols)
check("the vest is under the skin again (its dent)", report_run([vest], colours=True, full_mm=2.5)["under"]
      == len(dent))
ours = P.owned_colours(vest.data)
check("the report's layer is suffixed beside the user's", ours is not None and ours.name != P.COLOUR_ATTR
      and vest.data.color_attributes[P.COLOUR_ATTR].data_type == "FLOAT_COLOR", ours and ours.name)
push([vest], gap_mm=GAP)
ours = P.owned_colours(vest.data)
c = np.empty(len(ours.data) * 4, np.float32)
ours.data.foreach_get("color", c)
want = P.ramp(*clearance(vest), 2.5)
u = np.empty(len(user_cols), np.float32)
vest.data.color_attributes[P.COLOUR_ATTR].data.foreach_get("color", u)
check("the report's layer shows the new measurement", np.allclose(c.reshape(-1, 4), want, atol=1e-4)
      and not (c.reshape(-1, 4)[:, 0] == 1.0).any())
keep = vest.vertex_groups.new(name="Keep")               # the dent held: it stays 2 mm under, and shows its depth
keep.add(dent.tolist(), 1.0, "REPLACE")
put(vest, co0)
push([vest], gap_mm=GAP, protect="Keep")
P.owned_colours(vest.data).data.foreach_get("color", c)
check("... red at the depth the report was made with (2.5 mm), not at 5 mm", np.allclose(
      c.reshape(-1, 4), P.ramp(*clearance(vest), 2.5), atol=1e-4) and not np.allclose(
      c.reshape(-1, 4), P.ramp(*clearance(vest), 5.0), atol=1e-2), str(c.reshape(-1, 4)[dent[0]].round(2)))
vest.vertex_groups.remove(keep)
owned = P.owned_colours(vest.data)                       # keyed: a change of frame brings the old colours back
put(vest, co0)
vest.data.keyframe_insert(f'color_attributes["{owned.name}"].data[{int(dent[0])}].color', frame=1)
old_colour, order = tuple(owned.data[int(dent[0])].color), []
real_refresh, real_again = PO._refresh, PO._Skin.again
PO._refresh = lambda *a_: (order.append("colours"), real_refresh(*a_))[1]
PO._Skin.again = lambda self, fi: (order.append(fi), real_again(self, fi))[1]
ran = push([vest], gap_mm=GAP, use_range=True, frame_start=1, frame_end=2)
PO._refresh, PO._Skin.again = real_refresh, real_again
P.owned_colours(vest.data).data.foreach_get("color", c)
check("... keyed colours, over a range: the new ones show on return", ran == {"FINISHED"}
      and clearance(vest)[0][dent[0]] >= GAP - 0.05 and not np.allclose(c.reshape(-1, 4)[dent[0]], old_colour, atol=0.1)
      and np.allclose(c.reshape(-1, 4), P.ramp(*clearance(vest), 2.5), atol=1e-4),
      f"{np.round(old_colour, 2)} -> {c.reshape(-1, 4)[dent[0]].round(2)}")
check("... every sampled frame is checked again once they are written", order == [0, 1, "colours", 0, 1, "colours"],
      str(order))
vest.data.animation_data_clear()
put(vest, co0)
layer = P.owned_colours(vest.data)                       # a garment that would follow these colours, at frame 2 only
layer.data.foreach_set("color", np.full(len(layer.data) * 4, 0.5, np.float32))
scene.frame_set(2)
real_evaluated = PB.evaluated


def coloured(context, obj):
    points, *rest = real_evaluated(context, obj)
    new = obj == vest and scene.frame_current == 2 and P.owned_colours(vest.data).data[0].color[0] != 0.5
    return (points + 0.004 * new, *rest)


PB.evaluated = coloured
given_back("a garment following the report's colours at the frame shown only", [vest],
           "Vest moves as the Penetration Report is written",
           lambda: all(abs(x - 0.5) < 1e-6 for e in P.owned_colours(vest.data).data for x in e.color),
           use_range=True, frame_start=1, frame_end=1)
PB.evaluated = real_evaluated
scene.frame_set(1)
push([vest], gap_mm=GAP)
check("the user's layer is unchanged", np.array_equal(u, user_cols))
check("the report on the armature has no stale worst vertex", stored()["under"] == 0
      and "worst_vertex" not in stored(), str(stored()))

# --- a crossing-only garment: nothing moved, its crossing faces reported
shoulder, elbow = bone_world("upperarm_l"), bone_world("lowerarm_l")
x, y, z = (shoulder[0] + elbow[0]) / 2, elbow[1], (shoulder[2] + elbow[2]) / 2
me = bpy.data.meshes.new("Blade")
me.from_pydata([(x, y - 0.25, z - 0.25), (x, y + 0.25, z - 0.25), (x, y + 0.25, z + 0.25), (x, y - 0.25, z + 0.25)],
               [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 1, 2, 3)])
blade = bpy.data.objects.new("Blade", me)
scene.collection.objects.link(blade)
blade_co = mesh_points(blade).copy()
push([blade], gap_mm=GAP)
level, msg = last["message"]
check("a crossing-only garment: nothing moved, its crossing face reported", np.array_equal(mesh_points(blade),
      blade_co) and "nothing to push" in msg and stored().get("crossing_faces") == 1, msg)
bpy.data.objects.remove(blade)

# --- Crossing Faces (#111): a 96 mm square of two triangles 6 mm under the top of the head, its corners outside
head_pts, _ = skin_world(head)
crown_top = head_pts[np.argmax(head_pts[:, 2])]
crown_at, crown_r = crown_top - np.array((0.0, 0.0, 0.006 * UNIT)), 0.048 * UNIT


def crown(name, split=False, quad=False, loose=False):
    """The square, its diagonal 0-2; with `split`, its second face holds a copy of corner 2 (vertex 4), a split seam;
    with `quad`, one quad; with `loose`, a vertex on its own (4) 10 mm under the top of the head."""
    me_ = bpy.data.meshes.new(name)
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1)) + (((1, 1),) if split else ())
    pts_ = [tuple(crown_at + (i * crown_r, j * crown_r, 0.0)) for i, j in corners]
    if loose:
        pts_.append(tuple(crown_top - np.array((0.0, 0.0, 0.010 * UNIT))))
    me_.from_pydata(pts_, [], [(0, 1, 2, 3)] if quad else [(0, 1, 2), (0, 4, 3) if split else (0, 2, 3)])
    me_.update()
    ob_ = bpy.data.objects.new(name, me_)
    scene.collection.objects.link(ob_)
    return ob_


halves_ = np.array([(0, 1, 2), (0, 2, 3)])


def put(obj, co):
    obj.data.vertices.foreach_set("co", np.asarray(co, np.float64).ravel())
    obj.data.update()


patch = crown("Patch")
patch_co = mesh_points(patch).copy()
was = report_run([patch], crossing=True, colours=False)
check("the crown patch: its four corners outside the skin, its two faces crossing it", was["under"] == 0
      and was["ambiguous"] == 0 and was["crossing_faces"] == 2, str(was))
push([patch], gap_mm=3.0, falloff_mm=14.0)
level, msg = last["message"]
check("Crossing Faces off: nothing moves, and the Info log says how to push the faces out",
      np.array_equal(mesh_points(patch), patch_co) and "nothing to push" in msg
      and any("turn on Crossing Faces" in d for d in last["details"]), msg)
push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True)
level, msg = last["message"]
now = report_run([patch], crossing=True, colours=False)
s, a = clearance(patch)
moved_mm = np.linalg.norm(mesh_points(patch) - patch_co, axis=1) * 1000.0 / UNIT
check("Crossing Faces on: no face crosses the skin now, and no vertex is under it", now["crossing_faces"] == 0
      and now["under"] == 0 and (s > 0).all() and "none crosses it now" in msg,
      f"{msg}; {now}; corners moved {moved_mm.round(2)} mm")
put(patch, patch_co)
hold = patch.vertex_groups.new(name="Hold")
hold.add([0, 1, 2, 3], 1.0, "REPLACE")
push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True, protect="Hold")
level, msg = last["message"]
check("every corner protected: nothing moves, and the Info log says the faces can't be moved out",
      np.array_equal(mesh_points(patch), patch_co)
      and any("can't be moved out by their corners" in d for d in last["details"]), f"{msg}; {last['details']}")
patch.vertex_groups.remove(hold)
hold = patch.vertex_groups.new(name="Hold")
hold.add([1], 1.0, "REPLACE")
push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True, protect="Hold")
level, msg = last["message"]
now = report_run([patch], crossing=True, colours=False)
moved_mm = np.linalg.norm(mesh_points(patch) - patch_co, axis=1) * 1000.0 / UNIT
check("one corner protected: it stays, the others move, and no vertex goes under the skin",
      moved_mm[1] == 0.0 and (moved_mm[[0, 2, 3]] > 0).any() and now["under"] == 0,
      f"{msg}; {now}; corners moved {moved_mm.round(2)} mm")
bpy.data.objects.remove(patch)
seam = crown("SeamPatch", split=True)
seam_co = mesh_points(seam).copy()
hold = seam.vertex_groups.new(name="Hold")
hold.add([2], 1.0, "REPLACE")
push([seam], gap_mm=3.0, falloff_mm=14.0, faces=True, protect="Hold")
level, msg = last["message"]
moved_mm = np.linalg.norm(mesh_points(seam) - seam_co, axis=1) * 1000.0 / UNIT
check("a protected corner split along a seam: neither copy moves, the seam stays closed",
      moved_mm[2] == 0.0 and moved_mm[4] == 0.0 and moved_mm[[0, 1, 3]].any(), f"{msg}; moved {moved_mm.round(2)} mm")
bpy.data.objects.remove(seam)
mixed = crown("MixedPatch", loose=True)
mixed_co = mesh_points(mixed).copy()
hold = mixed.vertex_groups.new(name="Hold")
hold.add([4], 1.0, "REPLACE")
push([mixed], gap_mm=3.0, falloff_mm=14.0, faces=True, protect="Hold")
level, msg = last["message"]
now = report_run([mixed], crossing=True, colours=False)
moved_mm = np.linalg.norm(mesh_points(mixed) - mixed_co, axis=1) * 1000.0 / UNIT
check("a protected vertex under the skin and two crossing faces: the faces are pushed out, the vertex stays, and the "
      "status bar doesn't say nothing was pushed", msg.startswith("Left in place: 1 vertex under the skin")
      and "pushed out 2 faces crossing the skin, none crosses it now" in msg and moved_mm[4] == 0.0
      and moved_mm[:4].any() and now["crossing_faces"] == 0, f"{msg}; {now}")
bpy.data.objects.remove(mixed)
quad = crown("QuadPatch", quad=True)
real_evaluated, real_face_pushes, sampled = PB.evaluated, U.face_pushes, []


def other_diagonal(context, obj):
    """The quad as Blender may split it once it moves: along its other diagonal."""
    co_, tris_, polys_ = real_evaluated(context, obj)
    if obj.name == "QuadPatch":
        tris_, polys_ = np.array([(0, 1, 3), (1, 2, 3)]), np.array([0, 0])
    return co_, tris_, polys_


def sampling(corners, *args, **kwargs):
    sampled.extend(np.asarray(corners).tolist())
    return real_face_pushes(corners, *args, **kwargs)


PB.evaluated, U.face_pushes = other_diagonal, sampling
try:
    push([quad], gap_mm=3.0, falloff_mm=14.0, faces=True)
finally:
    PB.evaluated, U.face_pushes = real_evaluated, real_face_pushes
level, msg = last["message"]
check("a quad split along another diagonal when measured: the faces sampled are its triangles as measured",
      sampled and all(t in ([0, 1, 3], [1, 2, 3]) for t in sampled) and "none crosses it now" in msg,
      f"{msg}; sampled {sampled}")
bpy.data.objects.remove(quad)
worn = crown("WornPatch")
bind_to([worn])
worn_co = mesh_points(worn).copy()
was = report_run([worn], crossing=True, colours=False)
push([worn], gap_mm=3.0, falloff_mm=14.0, faces=True)
level, msg = last["message"]
now = report_run([worn], crossing=True, colours=False)
check("bound with Bind to Body: its crossing faces are pushed out too, through its skinning",
      worn.modifiers and was["crossing_faces"] == 2 and now["crossing_faces"] == 0 and now["under"] == 0
      and not np.array_equal(mesh_points(worn), worn_co), f"{msg}; {was} -> {now}")
bpy.data.objects.remove(worn)
worn = crown("WornRange")
bind_to([worn])
real_score, scores = U.crossing_score, []


def scored(frames):
    scores.append((len(frames), real_score(frames)))
    return scores[-1][1]


U.crossing_score = scored
try:
    push([worn], gap_mm=3.0, falloff_mm=14.0, faces=True, use_range=True, frame_start=1, frame_end=3)
finally:
    U.crossing_score = real_score
level, msg = last["message"]
check("over three frames, the two faces that cross at each count as two, not six, in the score of a round",
      scores and scores[0][0] == 3 and scores[0][1][0] == 2 and "none crosses it now" in msg, f"{scores}; {msg}")
bpy.data.objects.remove(worn)

# --- what the status bar and the Info log say of the crossing faces
st, line = PO._crossing_lines(True, [({0, 1}, {0, 1}, {2, 3, 4}, {})])
check("crossing faces the pushes made cross are counted apart from those pushed out",
      st == "pushed out 2 faces crossing the skin, 3 others cross it now"
      and line == "3 garment faces cross the skin with no vertex under it: subdivide them and push again",
      f"{st}; {line}")
st, line = PO._crossing_lines(True, [(set(), {5, 6}, {6}, {})])
check("... none crossed before, two once the vertices moved: the face pushes are still said",
      st == "pushed out 1 of 2 faces crossing the skin (2 of them once the vertices moved), 1 still crosses it", st)
st, line = PO._crossing_lines(True, [({1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}, {1, 2, 3, 4, 5},
                                      {1: "protected", 2: "edge", 3: "held", 4: "edgewise"})])
check("... each face left counted with its own reason, and the others told to subdivide",
      st == "pushed out none of 5 faces crossing the skin, 5 still cross it"
      and line == "5 garment faces cross the skin with no vertex under it: 3 can't be moved out by their corners free "
      "to move (1 with a protected corner, 1 with a corner by an open edge of the skin, 1 with a corner held back, as "
      "moving it took the cloth toward the skin or turned a face over); 1 crosses a thin part of the skin edgewise (an "
      "ear, the edge of a finger), which moving its corners can't clear: move it by hand; subdivide the other and push "
      "again",
      f"{st}; {line}")
st, line = PO._crossing_lines(False, [({1}, set(), {1}, {})])
check("... Crossing Faces off: no face push said, and how to push the face out", st == "" and line ==
      "1 garment face crosses the skin with no vertex under it: turn on Crossing Faces to push it out by its corners",
      f"{st}; {line}")

# a fan over the crown: its middle vertex 5 mm under the skin; once the vertex pass takes it out, its faces cross
fan_me = bpy.data.meshes.new("Fan")
fan_me.from_pydata([tuple(crown_at + (i * crown_r, j * crown_r, 0.0)) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                   + [tuple(crown_top - np.array((0.0, 0.0, 0.005 * UNIT)))], [],
                   [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
fan_me.update()
fan = bpy.data.objects.new("Fan", fan_me)
scene.collection.objects.link(fan)
fan_co = mesh_points(fan).copy()
was = report_run([fan], crossing=True, colours=False)
push([fan], gap_mm=0.3, falloff_mm=0.0, faces=True)
level, msg = last["message"]
now = report_run([fan], crossing=True, colours=False)
check("a fan whose middle vertex is under the skin: no face crosses before, the vertex pass makes them cross, and "
      "the status bar says the faces were pushed out", was["under"] == 1 and was["crossing_faces"] == 0
      and "faces crossing the skin (4 of them once the vertices moved), none crosses it now" in msg
      and now["crossing_faces"] == 0 and now["under"] == 0, f"{msg}; {was} -> {now}")
put(fan, fan_co)

# a round that leaves the crossing faces no fewer and no less deep is given back
real_face_pushes, real_solve, solves = U.face_pushes, U.solve, []


def downward(corners, points, *args, **kwargs):
    """What the faces ask, turned 1 mm down: deeper into the skin."""
    d, left, deep = real_face_pushes(corners, points, *args, **kwargs)
    return np.where(d.any(1)[:, None], (0.0, 0.0, -0.001 * UNIT), 0.0), left, deep


def counted(*args, **kwargs):
    solves.append(1)
    return real_solve(*args, **kwargs)


patch = crown("Patch")
patch_co = mesh_points(patch).copy()
U.face_pushes, U.solve = downward, counted
try:
    push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True)
finally:
    U.face_pushes, U.solve = real_face_pushes, real_solve
level, msg = last["message"]
now = report_run([patch], crossing=True, colours=False)
check("a face round that leaves the faces deeper is given back: the patch is back where it was, without being "
      "worked out again", np.array_equal(mesh_points(patch), patch_co) and len(solves) == 2
      and "pushed out none of 2 faces crossing the skin, 2 still cross it" in msg and now["crossing_faces"] == 2
      and any("subdivide them and push again" in d for d in last["details"]), f"{msg}; {len(solves)} solves")

# the passes of the face rounds, those that drop pushes included, are capped
real_below, passes_cap = U.below, U.FACE_PASSES


def always_lower(signed_mm, ambiguous, floor):
    """Every vertex lower than the vertex pass left it: each push is dropped, a pass at a time."""
    return np.ones(len(signed_mm), bool)


for cap, want in ((U.FACE_PASSES, 3), (1, 2)):
    solves.clear()
    U.below, U.solve, U.FACE_PASSES = always_lower, counted, cap
    try:
        push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True)
    finally:
        U.below, U.solve, U.FACE_PASSES = real_below, real_solve, passes_cap
    level, msg = last["message"]
    check(f"pushes dropped at every pass, at most {cap} face pass{'es' if cap > 1 else ''}: {want} solves, the "
          "patch back as the vertex pass left it, and its faces said to be held back, not to subdivide",
          len(solves) == want and np.array_equal(mesh_points(patch), patch_co)
          and any("they can't be moved out by their corners free to move (2 with a corner held back" in d
                  for d in last["details"]) and not any("subdivide" in d for d in last["details"]),
          f"{len(solves)} solves; {msg}; {last['details']}")
real_turned = U.turned
U.turned = lambda before, after, tris: np.ones(len(before), bool)     # every face turned over by any push
try:
    push([patch], gap_mm=3.0, falloff_mm=14.0, faces=True)
finally:
    U.turned = real_turned
level, msg = last["message"]
check("a push that turns a face over is dropped, as one that takes the cloth lower: the patch back as the vertex "
      "pass left it", np.array_equal(mesh_points(patch), patch_co)
      and any("2 with a corner held back, as moving it took the cloth toward the skin or turned a face over" in d
              for d in last["details"]), f"{msg}; {last['details']}")
bpy.data.objects.remove(patch)
bpy.data.objects.remove(fan)


def given_back(refused_before, refused_now):
    """A garment of two triangles given back to a state in which `refused_before` were refused, `refused_now` being
    refused since: the reasons `explain` gives the faces that still cross."""
    g = PO._Garment.__new__(PO._Garment)
    g.co = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
    none4 = np.zeros(4, bool)
    g.moves, g.push, g.push_frame = np.zeros((4, 3)), np.zeros((4, 3)), np.full(4, -1)
    g.refused, g.fixed, g.protected, g.frozen = np.array(refused_now, bool), none4.copy(), none4, none4
    g.kept = {"score": (2, 1.0), "left": {}, "moves": g.moves.copy(), "push": g.push.copy(),
              "push_frame": g.push_frame.copy(), "refused": np.array(refused_before, bool), "fixed": none4.copy()}
    g.give_back()
    g.crossing_at = [(halves_, np.array([0, 1]))]
    g.explain()
    return g.faces_left


check("given back: a corner already refused in the state given back makes no face held, one refused since does",
      given_back([0, 1, 0, 0], [0, 1, 0, 0]) == {}
      and given_back([0, 1, 0, 0], [0, 1, 0, 1]) == {1: "held"}, str(given_back([0, 1, 0, 0], [0, 1, 0, 1])))

# a square across the ear edgewise, its corners outside the skin: nothing to push it by, and the Info log says so
upper = head_pts[head_pts[:, 2] > crown_top[2] - 0.12 * UNIT]
ear_tip = upper[np.argmax(upper[:, 0])]
surface = PB.SkinSurface(bpy.context, [body, head])
ear_q = lambda p: surface.signed(np.asarray(p, float), normals=True)     # noqa: E731
square_at, side = None, 0.003 * UNIT
for off in [(-x, y, -z) for x in (0.007, 0.005, 0.009) for y in (0.004, 0.002, 0.006, 0.0) for z in (0.007, 0.005,
                                                                                                    0.009)]:
    c = ear_tip + np.array(off) * UNIT
    sq = np.array([c + (i * side, j * side, 0.0) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    s_, a_, _ = ear_q(sq)
    if (s_ > 0.5).all() and not a_.any():
        _, left_, deep_ = U.face_pushes(halves_, sq, np.ones(4, bool), ear_q, 3.0, PB.mm_per_unit(bpy.context))
        if (deep_ > 0).all() and (left_ == U.LEFT_EDGEWISE).all():
            square_at = sq
            break
check("a 6 mm square across the ear edgewise, its corners outside the skin, found by the ear's tip",
      square_at is not None, str(ear_tip))
if square_at is not None:
    ear_me = bpy.data.meshes.new("EarPatch")
    ear_me.from_pydata([tuple(p) for p in square_at], [], [(0, 1, 2), (0, 2, 3)])
    ear_me.update()
    ear = bpy.data.objects.new("EarPatch", ear_me)
    scene.collection.objects.link(ear)
    ear_co = mesh_points(ear).copy()
    was = report_run([ear], crossing=True, colours=False)
    push([ear], gap_mm=3.0, falloff_mm=14.0, faces=True)
    level, msg = last["message"]
    check("... Crossing Faces leaves it where it is, and says it crosses a thin part edgewise, not that it is "
          "protected", was["crossing_faces"] == 2 and np.array_equal(mesh_points(ear), ear_co)
          and any("they cross a thin part of the skin edgewise" in d for d in last["details"])
          and not any("protected" in d for d in last["details"]), f"{msg}; {last['details']}")
    bpy.data.objects.remove(ear)

# --- the head rig of split skeletons, and a mirrored unbound garment, come later; first a range on the sleeve
wrist = bone_world("hand_l") - shoulder


def along_arm(p):
    t = (p - shoulder) @ wrist / (wrist @ wrist)
    off = np.linalg.norm(p - shoulder - t[:, None] * wrist, axis=1)
    return (t > 0.1) & (t < 0.95) & (off < 0.08 * UNIT)


sleeve = garment("Sleeve", along_arm)
bind_to([sleeve])
pb = arm.pose.bones["lowerarm_l"]
pb.rotation_mode = "XYZ"
best = None
for axis in range(3):
    for sign in (1, -1):
        e = Euler((0, 0, 0))
        e[axis] = sign * math.radians(120)
        pb.rotation_euler = e
        d = np.linalg.norm(bone_world("hand_l") - shoulder)
        if best is None or d < best[0]:
            best = (d, e.copy())
bent = best[1]
pb.rotation_euler = Euler((0, 0, 0))
pb.keyframe_insert("rotation_euler", frame=1)
pb.rotation_euler = bent
pb.keyframe_insert("rotation_euler", frame=10)
sleeve_co = mesh_points(sleeve).copy()
pre = []
for f in range(1, 11):                                  # the fixture's own measurement: which vertex, which frame
    scene.frame_set(f)
    pre.append(clearance(sleeve))
pre_s = np.stack([p[0] for p in pre])
pre_under = np.stack([P.under(*p) for p in pre])
deepest = np.argmin(np.where(pre_under, pre_s, np.inf), axis=0) + 1
at10 = np.flatnonzero(pre_under.any(0) & (deepest == 10) & ~np.stack([p[1] for p in pre]).any(0))
known = int(at10[np.argmin(pre_s[9, at10])]) if len(at10) else -1     # the deepest seed deepest at frame 10
scene.frame_set(4)
push([sleeve], gap_mm=GAP, use_range=True, frame_start=1, frame_end=10, frame_step=1)
check("the frame is given back after the range", scene.frame_current == 4, str(scene.frame_current))
level, msg = last["message"]
print("  ", msg)
g = last["garments"]["Sleeve"]
check("over frames 1-10 the sleeve has seeds deepest at the fully bent frame", known >= 0
      and g.seed[known], f"{g.seed.sum()} seeds, statuses {np.bincount(g.status, minlength=4)}")
scene.frame_set(10)
s, a = clearance(sleeve)
check(f"that seed (vertex {known}, {-pre_s[9, known]:.2f} mm deep) ends at least the gap above the skin at frame 10",
      known >= 0 and s[known] >= GAP - 0.05, f"{s[known]:.3f} mm")
scene.frame_set(1)
pushed_report = stored()
check("a Penetration Report over the same range agrees with what Push Out stored",
      report_run([sleeve], use_range=True, frame_start=1, frame_end=10, colours=False) == pushed_report,
      f"{pushed_report}")

# --- an unkeyed bent pose at a subframe, Frame Range off: the move is for that pose; frame and pose given back
sleeve.data.vertices.foreach_set("co", sleeve_co.astype(np.float32).ravel())
sleeve.data.update()
scene.frame_set(3, subframe=0.5)
pb.rotation_euler = bent
bpy.context.view_layer.update()
s_before, a_before = clearance(sleeve)
push([sleeve], gap_mm=GAP)
g = last["garments"]["Sleeve"]
s_after, a_after = clearance(sleeve)
check("at an unkeyed bent pose on a subframe: the seeds of that pose are pushed out",
      g.seed.sum() == int(P.under(s_before, a_before).sum()) > 0
      and (s_after[ids_of(g)[g.status == U.CLEARED]] >= GAP - 0.05).all(), f"{g.seed.sum()} seeds")
check("... the frame and the unkeyed pose are given back", scene.frame_current == 3
      and scene.frame_subframe == 0.5 and np.allclose(tuple(pb.rotation_euler), tuple(bent)))
sleeve.modifiers[0].use_deform_preserve_volume = True
push([sleeve], gap_mm=GAP, use_range=True, frame_start=1, frame_end=4)
check("... and on refusal", scene.frame_current == 3 and scene.frame_subframe == 0.5
      and np.allclose(tuple(pb.rotation_euler), tuple(bent)) and "Preserve Volume" in last["error"])
sleeve.modifiers[0].use_deform_preserve_volume = False
arm.animation_data_clear()
pb.rotation_euler = Euler((0, 0, 0))
scene.frame_set(1)

# --- a full-body garment over ten frames: the skin is built once per frame, and what is said is what is measured
wearing = [bone_world("lowerarm_l"), bone_world("calf_r")]
suit = garment("Suit", lambda p: p[:, 2] < 1.45, dent=lambda p: near(wearing[0], 0.06)(p) | near(wearing[1], 0.05)(p),
               out_m=0.001, in_m=-0.0015)
bind_to([suit])
pb.rotation_euler = Euler((0, 0, 0))
pb.keyframe_insert("rotation_euler", frame=1)
pb.rotation_euler = bent
pb.keyframe_insert("rotation_euler", frame=10)
scene.frame_set(1)
built = [0]
real_skin = P.Skin


class counted(real_skin):
    def __init__(self, *a):
        built[0] += 1
        super().__init__(*a)


P.Skin = counted
start = time.time()
report_run([suit], use_range=True, frame_start=1, frame_end=10, colours=False)
took, per_report = [time.time() - start], built[0]
start, built[0] = time.time(), 0
ran = push([suit], gap_mm=GAP, use_range=True, frame_start=1, frame_end=10)
took.append(time.time() - start)
P.Skin = real_skin
g = last["garments"]["Suit"] if last["garments"] else None
check(f"a full-body garment ({len(suit.data.vertices)} vertices) over frames 1-10: the skin is built once per frame",
      ran == {"FINISHED"} and len(suit.data.vertices) > 30000 and per_report == built[0] == 10,
      f"{built[0]} skins built; {took[1]:.1f} s, the report {took[0]:.1f} s")
print("  ", last["message"], *last["details"], sep="\n     ")
pushed_report = stored()
fresh = report_run([suit], use_range=True, frame_start=1, frame_end=10, colours=False)
check("... and a Penetration Report over the same range agrees with what Push Out stored", fresh == pushed_report,
      f"{pushed_report}")
s_all, deeper = [], np.zeros(len(g.seed), bool)
for f in range(1, 11):
    scene.frame_set(f)
    s, a = clearance(suit)
    s_all.append(s)
    deeper |= g.moved & g.seed & P.under(s, a) & (s < g.frames[f - 1]["signed"] - P.UNDER_MM)
worst_now, worst_then = np.min(s_all, axis=0), np.min([x["signed"] for x in g.frames], axis=0)
check("... a vertex deeper at another frame than it was there is counted apart",
      deeper.any() and said("Pushed at their deepest frame, but deeper than before at another one: "
                           f"{deeper.sum()} vert"),
      f"{deeper.sum()} of {g.seed.sum()}")
check("... and none that moved ends deeper, over the frames, than it started",
      (worst_now[g.moved & g.seed] > worst_then[g.moved & g.seed]).all(),
      f"{(g.seed & ~g.moved).sum()} given back their place")
arm.animation_data_clear()
pb.rotation_euler = Euler((0, 0, 0))
scene.frame_set(1)
bpy.data.objects.remove(suit)

# --- the neck seam: a collar inside it moves while the seam is closed, not where it opens
quads = [p.vertices[:] for p in body.data.polygons]
tris = np.array([(q[0], q[k], q[k + 1]) for q in quads for k in range(1, len(q) - 1)])
rim = P.open_vertices(tris, len(body.data.vertices))
collar = garment("Collar", lambda p: rim, out_m=-0.001)
check("the collar is the body's neck rim, 1 mm inside", len(collar.data.vertices) == int(rim.sum()) > 50
      and P.under(*clearance(collar)).all(), str(len(collar.data.vertices)))
bind_to([collar])
collar_co = mesh_points(collar).copy()
head.keyframe_insert("location", index=2, frame=1)
head.location.z += 0.001
head.keyframe_insert("location", index=2, frame=2)
head.location.z -= 0.001
scene.frame_set(2)
open_at_2 = clearance(collar)[1]
scene.frame_set(1)
push([collar], gap_mm=GAP, falloff_mm=0.0, use_range=True, frame_start=1, frame_end=2)
level, msg = last["message"]
check("over a range where the head moves 1 mm off the body: the collar vertices ambiguous there don't move",
      open_at_2.sum() > len(open_at_2) // 2 and np.array_equal(mesh_points(collar)[open_at_2],
                                                                collar_co[open_at_2]) and said("open edge"),
      f"{open_at_2.sum()} ambiguous at frame 2; {msg}")
head.animation_data_clear()
scene.frame_set(1)
push([collar], gap_mm=GAP, falloff_mm=0.0)
s, a = clearance(collar)
check("with the seam closed: the collar's vertices are seeds and move out", not a.any()
      and (s >= GAP - 0.05).mean() > 0.9 and not P.under(s, a).any(), f"lowest {s.min():.3f} mm")

# --- a mirrored (negative scale) unbound garment
flip = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
mirror = garment("Mirror", near(chest, 0.08), dent=near(chest, 0.02), matrix=flip)
check("the mirrored garment's object has a negative scale and its dent is under",
      np.linalg.det(np.array(mirror.matrix_world)[:3, :3]) < 0 and P.under(*clearance(mirror)).sum() > 5)
push([mirror], gap_mm=GAP)
s, a = clearance(mirror)
mdent = np.flatnonzero([len(v.groups) > 0 for v in mirror.data.vertices])
check("mirrored, unbound: the seeds clear the skin by the gap", (s[mdent] >= GAP - 0.05).all()
      and not P.under(s, a).any(), f"lowest {s[mdent].min():.3f} mm")

# --- centimetres, the rig scaled unevenly, the garment's object turned, an unkeyed bent elbow
mfb.unregister()
reset_scene()
mfb.register()
PO.MFB_OT_push_out._message = spy
build("C", metres=False)
UNIT = 100.0
check("assembled in centimetres", abs(scene.unit_settings.scale_length - 0.01) < 1e-9)
arm.scale = (1.1, 0.9, 1.0)
arm.rotation_euler = Euler((0.0, 0.0, math.radians(20)))
bpy.context.view_layer.update()
shoulder = bone_world("upperarm_l")
wrist = bone_world("hand_l") - shoulder
forearm = shoulder + 0.75 * wrist
turned = Matrix.Translation((5.0, -3.0, 2.0)) @ Euler((0.3, 0.0, math.radians(90))).to_matrix().to_4x4()
cm_sleeve = garment("CmSleeve", along_arm, dent=near(forearm, 2.0), out_m=0.05, in_m=-0.2, matrix=turned)
bind_to([cm_sleeve])
pb = arm.pose.bones["lowerarm_l"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = Euler((0, 0, 0))
pb.rotation_euler[next(i for i in range(3) if bent[i])] = 0.5 * bent[next(i for i in range(3) if bent[i])]
bpy.context.view_layer.update()
cdent = np.flatnonzero([len([g for g in v.groups if g.group == cm_sleeve.vertex_groups["Dent"].index]) > 0
                        for v in cm_sleeve.data.vertices])
s, a = clearance(cm_sleeve)
check("centimetres: the dent is under the skin at the bent pose", P.under(s, a)[cdent].mean() > 0.9,
      f"{P.under(s, a)[cdent].sum()} of {len(cdent)}")
push([cm_sleeve], gap_mm=GAP)
s, a = clearance(cm_sleeve)
g = last["garments"]["CmSleeve"]
check("centimetres, uneven rig scale, turned garment, bent elbow: the seeds clear the skin by the gap",
      g.seed.any() and (s[g.seed] >= GAP - 0.05).all() and (g.status == U.CLEARED).all(),
      f"{g.seed.sum()} seeds, lowest {s[g.seed].min():.3f} mm" if g.seed.any() else last["error"])

# --- split skeletons: a garment bound to the head rig is refused
mfb.unregister()
reset_scene()
mfb.register()
res = build("S", combine_skeletons=False)
head_arm = head.parent
cap = garment("Cap", lambda p: p[:, 2] > np.percentile(p[:, 2], 90), source=head)
mod = cap.modifiers.new("Armature", "ARMATURE")
mod.object = head_arm
refused("an Armature on the head rig (split skeletons)", [cap], "head rig")

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)

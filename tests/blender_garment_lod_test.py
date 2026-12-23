"""Headless test of Garment LODs (blender/garment_lod.py) and Export to Unreal's LOD Files, on the archetype body.

blender -b --factory-startup --python tests/blender_garment_lod_test.py -- <ArchetypeDNA folder> <out folder>

A shirt (the body's torso pushed out 6 mm, open at the neck, the arms and the waist, with the body's UV seams) is bound
with Bind to Body to a body assembled with LOD 0 and 1. Make Garment LODs makes LOD 1 to 3: each keeps about its
share of the triangles, every border and UV-seam vertex where it was, weights only on the joints that level of the body
DNA keeps, at most its number per vertex, normalized; nothing under that level's body (LOD 1 assembled, LOD 2 and 3
from the DNA); the copies go into the character's LOD collections, bound to the rig, and follow a pose. Making them
again replaces them; refusals change nothing. A clothing corrective a pose plays isn't in the copies' rest shape or
weights, and a material linked to the garment's object is on each copy. Export to Unreal leaves the LODs out unless LOD
Files is on, then writes <name>_LOD<n>.fbx with each level's meshes.
"""
import re
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
from _character import pose_joint  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, export_ue, rig  # noqa: E402
from mfb.blender import garment_lod as GL  # noqa: E402
from mfb.blender import meshio as MIO  # noqa: E402
from mfb.core import fbx_names  # noqa: E402
from mfb.core import garment_lod as G  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


reset_scene()
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(body_dna=scan.body, name="L", lods={0, 1}, blend_shapes=False, materials=False))
arm = res["armatures"]["body"]
body = bind.character_mesh(arm, "body")
scene = bpy.context.scene


def shirt(name="Shirt", distance=0.006):
    """The body's torso, pushed out along its normals: open at the neck, arms and waist."""
    me = body.data.copy()
    me.name = name
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    obj.vertex_groups.clear()
    obj.matrix_world = body.matrix_world.copy()
    bm = bmesh.new()
    bm.from_mesh(me)
    z = [v.co.z for v in bm.verts]
    lo, hi = min(z) + 0.55 * (max(z) - min(z)), min(z) + 0.80 * (max(z) - min(z))
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not (lo < v.co.z < hi and abs(v.co.x) < 0.2)],
                     context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co += distance * v.normal
    bm.to_mesh(me)
    bm.free()
    return obj


def weights_of(obj):
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: g.weight for g in v.groups if g.weight > 0} for v in obj.data.vertices]


def run(op, objs, **kw):
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0] if objs else None):
        try:
            return getattr(bpy.ops.mfb, op)(**kw)
        except RuntimeError as e:
            print("   refused:", str(e).strip().splitlines()[-1])
            return {"CANCELLED"}


def world(obj):
    m = np.array(obj.matrix_world)
    return MIO.positions(obj.data, np.float64) @ m[:3, :3].T + m[:3, 3]


def evaluated(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    m = np.array(ev.matrix_world)
    co = MIO.positions(me, np.float64) @ m[:3, :3].T + m[:3, 3]
    ev.to_mesh_clear()
    return co


def nearest_dist(a, b):
    """For each point of a, the distance to the nearest point of b (brute force in chunks)."""
    out = np.empty(len(a))
    for i in range(0, len(a), 512):
        d = np.linalg.norm(a[i:i + 512, None] - b[None], axis=2)
        out[i:i + 512] = d.min(1)
    return out


garment = shirt()
check("bind the shirt", run("bind_to_body", [garment], armature=arm.name) == {"FINISHED"})
g_faces = GL.triangles(garment.data)
g_world = world(garment)
g_weights = weights_of(garment)
protected = GL._protected(garment.data)
border_pts = g_world[protected]
print(f"   shirt: {len(garment.data.vertices)} vertices, {g_faces} triangles, {protected.sum()} kept in place")

# --- the body's levels, from the body DNA
info = GL.body_of(arm)
check("the archetype body has LOD 1 to 3", [lv.lod for lv in info.levels] == [1, 2, 3])
check("each level's influences and joints come from the body DNA",
      [lv.cap for lv in info.levels] == [8, 8, 4] and [len(lv.joints) for lv in info.levels] == [198, 108, 40],
      f"{[lv.cap for lv in info.levels]}, {[len(lv.joints) for lv in info.levels]}")
check("the default shares follow the body's levels", np.allclose([lv.ratio for lv in info.levels],
                                                                 G.ratios([30408, 7606, 3364, 998]), atol=0.01),
      str([round(lv.ratio, 4) for lv in info.levels]))

# --- refusals change nothing
loose = shirt("Loose")
before = len(bpy.data.objects)
check("an unbound mesh is refused", run("make_garment_lods", [loose]) == {"CANCELLED"}
      and len(bpy.data.objects) == before)
check("more levels than the body has are refused", run("make_garment_lods", [garment], levels=4) == {"CANCELLED"}
      and len(bpy.data.objects) == before and not GL.copies_of(garment))
meshes_before = len(bpy.data.meshes)
check("a refusal leaves no mesh behind", run("make_garment_lods", [garment, loose], levels=2) == {"CANCELLED"}
      and len(bpy.data.meshes) == meshes_before)
bpy.data.objects.remove(loose)

# --- without push out: the reduction alone
ratios = [lv.ratio for lv in info.levels]
check("make LOD 1 to 3, no push out", run("make_garment_lods", [garment], levels=3, ratios=ratios + [0.01] * 4,
                                          push_out=False) == {"FINISHED"})
copies = sorted(GL.copies_of(garment), key=lambda o: GL.mesh_lod(o))
check("three copies, named <garment>_LOD<n>", [o.name for o in copies] == ["Shirt_LOD1", "Shirt_LOD2", "Shirt_LOD3"],
      str([o.name for o in copies]))
faces = [GL.triangles(o.data) for o in copies]
check("each keeps fewer triangles than the one before", faces[0] < g_faces and faces[0] > faces[1] > faces[2],
      str(faces))
check("LOD 1 is near its share of the triangles (kept vertices can hold it above)",
      faces[0] <= max(ratios[0] * g_faces * 1.6, 50), f"{faces[0]} of {g_faces} for {ratios[0]:.2f}")
for o in copies:
    pts = world(o)
    d = nearest_dist(border_pts, pts)
    check(f"{o.name}: every border and UV-seam vertex is where it was", d.max() < 1e-6, f"max {d.max():.2e}")
    check(f"{o.name}: it has UVs and the shirt's material slots", len(o.data.uv_layers) == len(garment.data.uv_layers)
          and len(o.data.materials) == len(garment.data.materials))
    check(f"{o.name}: no shape keys, no temporary group", o.data.shape_keys is None
          and GL.KEEP_GROUP not in o.vertex_groups)
check("the shirt is left as it was", np.array_equal(world(garment), g_world) and weights_of(garment) == g_weights)
under_off = []
for o, lv in zip(copies, info.levels):
    skin = GL.skin_at(bpy.context, arm, info, lv)[0]
    s, a = skin.signed(world(o))
    under_off.append(int(((s < -0.01) & ~a).sum()))
print(f"   under each level's body without push out: {under_off}")

# --- with push out (the default): replaces the copies
old = [o.name for o in copies]
check("make them again, pushed out", run("make_garment_lods", [garment], levels=3, ratios=ratios + [0.01] * 4)
      == {"FINISHED"})
copies = sorted(GL.copies_of(garment), key=lambda o: GL.mesh_lod(o))
check("they replace those made before", [o.name for o in copies] == old and len(
    [o for o in bpy.data.objects if o.name.startswith("Shirt_LOD")]) == 3)
for o, lv in zip(copies, info.levels):
    w = weights_of(o)
    joints = set().union(*w)
    sums = np.array([sum(x.values()) for x in w])
    check(f"{o.name}: weights only on joints body LOD {lv.lod} keeps", joints <= lv.joints,
          f"{len(joints)} joints, extra {sorted(joints - lv.joints)[:5]}")
    check(f"{o.name}: at most {lv.cap} joints per vertex, every vertex weighted, normalized",
          max(len(x) for x in w) <= lv.cap and min(len(x) for x in w) >= 1 and np.allclose(sums, 1.0, atol=1e-5),
          f"{min(len(x) for x in w)}..{max(len(x) for x in w)}, sums {sums.min():.5f}..{sums.max():.5f}")
    skin, what, _ = GL.skin_at(bpy.context, arm, info, lv)
    s, a = skin.signed(world(o))
    under = int(((s < -0.01) & ~a).sum())
    check(f"{o.name}: nothing under the LOD {lv.lod} body ({what})", under == 0, f"{under} under")
    check(f"{o.name}: bound to the rig like the shirt", o.parent == arm and o.modifiers[0].type == "ARMATURE"
          and o.modifiers[0].object == arm and o.get("mfb_bound"))
    colls = [c for c in o.users_collection]
    check(f"{o.name}: in the character's LOD {lv.lod} collection", len(colls) == 1
          and colls[0].get("mfb_lod") == lv.lod and colls[0].name == f"L_LOD{lv.lod}", str([c.name for c in colls]))
body1 = next(o for o in arm.children if o.data.name.startswith("body_lod1_mesh"))
check("LOD 1 goes with the assembled LOD 1 body", copies[0].users_collection[0] in body1.users_collection)
lc = bpy.context.view_layer.layer_collection.children["L"].children
check("the new LOD collections are hidden, as the assembler hides its other LODs",
      lc["L_LOD2"].hide_viewport and lc["L_LOD3"].hide_viewport and not lc["L_LOD0"].hide_viewport)
check("the garment's levels are told apart", [GL.mesh_lod(o) for o in copies] == [1, 2, 3]
      and GL.mesh_lod(garment) == 0 and GL.mesh_lod(body) == 0)

# --- they follow a pose
for name in ("upperarm_l", "spine_04", "clavicle_r"):
    pb = arm.pose.bones.get(name)
    if pb is not None:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.3, 0.2, -0.25)
bpy.context.view_layer.update()
gp = evaluated(garment)
for o in copies:
    d = nearest_dist(evaluated(o), gp)
    check(f"{o.name} follows the posed shirt (95% within 15 mm)", np.quantile(d, 0.95) < 0.015,
          f"p95 {np.quantile(d, 0.95) * 1000:.1f} mm, max {d.max() * 1000:.1f} mm")
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix()
bpy.context.view_layer.update()

# --- a LOD alone isn't a garment
check("a LOD copy alone is refused", run("make_garment_lods", [copies[0]]) == {"CANCELLED"})
check("without Keep Seams and Borders", run("make_garment_lods", [garment], levels=3, ratios=ratios + [0.01] * 4,
                                             keep_seams=False) == {"FINISHED"})
copies = sorted(GL.copies_of(garment), key=lambda o: GL.mesh_lod(o))
faces = [GL.triangles(o.data) for o in copies]
near = all(f <= 1.1 * r * g_faces + 8 for f, r in zip(faces, ratios))
check("... each level comes near its share of the triangles", near,
      f"{faces} for {[round(r * g_faces) for r in ratios]}")

# --- a clothing corrective, which the pose plays, isn't part of the rest shape; nor are the materials all on the mesh
SHAPE = "upperarm_l_out_85"
fixed = shirt("Fixed", 0.02)
run("bind_to_body", [fixed], armature=arm.name)
fixed.data.materials.clear()
on_mesh, on_object = bpy.data.materials.new("OnMesh"), bpy.data.materials.new("OnObject")
fixed.data.materials.append(on_mesh)
fixed.data.materials.append(None)
fixed.material_slots[1].link, fixed.material_slots[1].material = "OBJECT", on_object
fixed.shape_key_add(name="Basis")
key = fixed.shape_key_add(name=SHAPE)
moved = MIO.positions(fixed.data, np.float64) + 0.03
key.data.foreach_set("co", moved.astype(np.float32).ravel())
fixed[rig.PROP_CORRECTIVES] = [SHAPE]
fixed.active_shape_key_index = 1
joint, turned = pose_joint(arm, SHAPE)
arm.pose.bones[joint].rotation_mode = "QUATERNION"
made = {}
for how in ("straight", "bent", "bent, shown alone"):
    arm.pose.bones[joint].rotation_quaternion = (1, 0, 0, 0) if how == "straight" else turned
    fixed.show_only_shape_key = "alone" in how
    rig.update_rig(arm, force=True)
    bpy.context.view_layer.update()
    if how == "bent":
        check("the pose plays the corrective", key.value > 0.9, f"{key.value:.2f}")
    r = run("make_garment_lods", [fixed], levels=2, ratios=ratios + [0.01] * 4)
    lods = sorted(GL.copies_of(fixed), key=GL.mesh_lod)
    made[how] = [(world(o), weights_of(o)) for o in lods]
for how in ("bent", "bent, shown alone"):
    same = [a[0].shape == b[0].shape and np.abs(a[0] - b[0]).max() < 1e-6 and a[1] == b[1]
            for a, b in zip(made["straight"], made[how])]
    check(f"LODs made with the arm {how} have the points and weights of those made with it straight",
          len(same) == 2 and all(same), str(same))
check("each LOD shows the garment's material in each slot, the object's own too",
      all([(s.link, s.material) for s in o.material_slots] == [("DATA", on_mesh), ("OBJECT", on_object)] for o in lods),
      str([[s.material and s.material.name for s in o.material_slots] for o in lods]))
for o in (*lods, fixed):
    bpy.data.objects.remove(o)
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix()
rig.update_rig(arm, force=True)
bpy.context.view_layer.update()

# --- Export to Unreal
def export(directory, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    for f in directory.iterdir():
        f.unlink()
    return export_ue.export_unreal(bpy.context, arm, str(directory), animation=False, dna=False, **kw)


def names_in(path):
    """The objects of an FBX file, without the .001 Blender gives the copies the export writes."""
    return {re.sub(r"\.\d{3}$", "", n) for n, c in fbx_names.object_names(path) if c == "Model"}


done = export(out / "plain")
check("LOD Files off: one FBX", sorted(done.files) == ["L.fbx"] or sorted(f for f in done.files if f.endswith(".fbx"))
      == ["L.fbx"], str(done.files))
models = names_in(out / "plain" / "L.fbx")
check("... without the garment LODs", "Shirt" in models and not any(n.startswith("Shirt_LOD") for n in models),
      str(sorted(models)))
check("... and says so", any("garment LODs" in w and "LOD Files" in w for w in done.warnings), str(done.warnings))

done = export(out / "lods", lod_files=True)
fbx = sorted(f for f in done.files if f.endswith(".fbx"))
check("LOD Files: <name>.fbx and <name>_LOD<n>.fbx", fbx == ["L.fbx", "L_LOD1.fbx", "L_LOD2.fbx", "L_LOD3.fbx"],
      str(fbx))
m0 = names_in(out / "lods" / "L.fbx")
check("LOD 0 holds the shirt and the LOD 0 body only", "Shirt" in m0 and "body_lod0_mesh" in m0
      and "body_lod1_mesh" not in m0 and not any(n.startswith("Shirt_LOD") for n in m0), str(sorted(m0)))
m1 = names_in(out / "lods" / "L_LOD1.fbx")
check("LOD 1 holds the shirt's LOD 1 and the LOD 1 body", {"Shirt_LOD1", "body_lod1_mesh"} <= m1
      and "Shirt" not in m1 and "Armature" in m1, str(sorted(m1)))
m3 = names_in(out / "lods" / "L_LOD3.fbx")
check("LOD 3 holds the shirt's LOD 3", "Shirt_LOD3" in m3 and "Armature" in m3, str(sorted(m3)))
check("a level without a body mesh is named", any("No body mesh in LOD 2, LOD 3" in w for w in done.warnings),
      str(done.warnings))

bpy.ops.object.select_all(action="DESELECT")
done = export(out / "clothes", lod_files=True, selected=[garment], skeleton="BODY")
fbx = sorted(f for f in done.files if f.endswith(".fbx"))
check("Selected Meshes Only brings the selected garment's LODs along", fbx == ["L.fbx", "L_LOD1.fbx", "L_LOD2.fbx",
                                                                             "L_LOD3.fbx"], str(fbx))
bones = {"Armature", *arm.data.bones.keys()}
check("... each file the shirt's level alone", names_in(out / "clothes" / "L_LOD2.fbx") - bones == {"Shirt_LOD2"}
      and "body_lod0_mesh" not in names_in(out / "clothes" / "L.fbx"))
check("... and no body warning for clothes alone", not any("No body mesh" in w for w in done.warnings),
      str(done.warnings))
try:
    export(out / "only", lod_files=True, selected=[copies[1]])
    check("only LOD copies selected is refused", False)
except export_ue.Refused as exc:
    check("only LOD copies selected is refused", "LOD 0" in str(exc), str(exc))

with bpy.context.temp_override(selected_objects=[]):
    r = bpy.ops.mfb.export_unreal(directory=str(out / "op"), armature=arm.name, lod_files=True, animation=False,
                                  dna=False)
check("the operator's LOD Files option writes the level files", r == {"FINISHED"}
      and (out / "op" / "L_LOD3.fbx").is_file())

print(f"{sum(results)}/{len(results)} passed")
sys.stdout.flush()
if bpy.app.background:
    sys.exit(0 if all(results) else 1)

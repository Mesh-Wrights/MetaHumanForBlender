"""Headless test of Nail Maker (Character Assembler): blender/nail_maker.py on the archetype body.

blender -b --factory-startup --python tests/blender_nail_maker_test.py -- <ArchetypeDNA folder> <out folder>

Assembles the archetype body, makes the fingernails and toenails, and checks: the panel, the refusals (they change
nothing), the two objects on the rig with their material, UVs and one vertex group per nail at weight 1, every nail on
its digit above the skin at rest (the next toe's too), each following its last joint rigidly when the fingers and toes
are curled (and staying above its own digit's skin there), making them again (the same object, its material kept, the
other kind untouched), and Export to Unreal with Selected Meshes Only and Body Only (the FBX read back holds the nails
skinned to the body's joints).
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, nail_maker, penetration  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import nail_maker as NM  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
CURL_DEGREES = 35.0             # each of a digit's last two joints, in the posed checks


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) != '' else ''}")


def run(arm, **kw):
    """(result, message) of Make Nails: an operator that reports an error raises in background mode."""
    with bpy.context.temp_override(active_object=arm, selected_objects=[arm] if arm else []):
        try:
            return bpy.ops.mfb.make_nails(**kw), ""
        except RuntimeError as exc:
            return {"CANCELLED"}, str(exc).strip().splitlines()[-1]


def evaluated_points(obj) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.array([obj.matrix_world @ v.co for v in me.vertices])
    finally:
        ev.to_mesh_clear()
    return co


def skin_tree(body, keep=None):
    """The body as it shows (posed), a BVH tree in world space; with `keep` ((V,) bools), only its triangles with a
    corner kept."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = [body.matrix_world @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        tris = [tuple(t.vertices) for t in me.loop_triangles]
    finally:
        ev.to_mesh_clear()
    if keep is not None:
        tris = [t for t in tris if keep[list(t)].any()]
    return BVHTree.FromPolygons(co, tris)


def outside(tree, points, mm_unit) -> tuple[int, float]:
    """(points inside the skin, the deepest in mm): inside when behind the nearest face's normal."""
    count, deepest = 0, 0.0
    for p in points:
        hit, normal, _, dist = tree.find_nearest(p.tolist() if hasattr(p, "tolist") else p)
        if hit is None:
            continue
        side = float(np.dot(np.array(p) - np.array(hit), np.array(normal)))
        if side < -1e-7:
            count += 1
            deepest = max(deepest, dist * mm_unit)
    return count, deepest


try:
    reset_scene()
    mfb.register()
    check("the Nail Maker panel sits under the Character Assembler",
          getattr(bpy.types, "MFB_PT_nail_maker", None) is not None
          and bpy.types.MFB_PT_nail_maker.bl_parent_id == "MFB_PT_assembler")
    check("Make Nails is undoable", "UNDO" in bpy.types.MFB_OT_make_nails.bl_options)
    res = assemble(AssembleOptions(body_dna=str(Path(folder) / "SKM_Body.dna"), name="Nl", blend_shapes=False,
                                   lights=False))
    arm = res["armatures"].get("body") or next(iter(res["armatures"].values()))
    body, _ = penetration._lod0([arm], "body")
    scene = bpy.context.scene
    mm_unit = penetration.mm_per_unit(bpy.context)
    objects_before = set(bpy.data.objects)
    check("the rig is found from itself and from its body", nail_maker.pick_rig(bpy.context) == arm)

    # refusals change nothing
    r, msg = run(arm, armature="NoSuchRig")
    check("a rig that isn't there is refused", r == {"CANCELLED"} and "NoSuchRig" in msg, msg)
    tips = set()
    for d in NM.digits():
        tips.update([d.last] + [b.name for b in arm.data.bones[d.last].children_recursive])
    renamed = [(vg, vg.name) for vg in body.vertex_groups if vg.name in tips]
    for vg, name in renamed:
        vg.name = "x_" + name
    r, msg = run(arm, armature=arm.name, digits="BOTH")
    for vg, name in renamed:
        vg.name = name
    check("a body without weights on the finger and toe joints is refused", r == {"CANCELLED"}
          and "no weights" in msg and "Nothing was changed" in msg, msg)
    check("a refusal makes no object", set(bpy.data.objects) == objects_before)

    # making them
    r, msg = run(arm, armature=arm.name, digits="BOTH", shape="ALMOND", length_mm=8.0, thickness_mm=0.7, curve=0.3)
    fingers, toes = nail_maker.nails_of(arm, "FINGERS"), nail_maker.nails_of(arm, "TOES")
    check("Make Nails makes the fingernails and the toenails", r == {"FINISHED"} and fingers is not None
          and toes is not None, msg)
    check("named after the rig", fingers.name == f"{arm.name} Fingernails" and toes.name == f"{arm.name} Toenails",
          f"{fingers.name}, {toes.name}")
    per_nail = 2 * NM.ROWS * NM.COLUMNS
    check("ten nails each", len(fingers.data.vertices) == 10 * per_nail and len(toes.data.vertices) == 10 * per_nail)
    for obj in (fingers, toes):
        mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
        check(f"{obj.name}: parented to the rig, deformed by it", obj.parent == arm and len(mods) == 1
              and mods[0].object == arm and mods[0].use_vertex_groups and obj.get("mfb_bound"))
        check(f"{obj.name}: the MFB Nails material and a UV map", obj.data.materials[:]
              and obj.data.materials[0].name == nail_maker.MATERIAL and len(obj.data.uv_layers) == 1)
        names = {vg.index: vg.name for vg in obj.vertex_groups}
        per_vertex = [[(names[g.group], g.weight) for g in v.groups] for v in obj.data.vertices]
        one = all(len(g) == 1 and abs(g[0][1] - 1.0) < 1e-6 for g in per_vertex)
        kinds = NM.digits(obj == fingers, obj == toes)
        check(f"{obj.name}: each vertex fully on one joint, the nail's digit's last", one
              and set(names.values()) == {d.last for d in kinds}
              and all(sum(1 for g in per_vertex if g[0][0] == d.last) == per_nail for d in kinds),
              sorted(names.values())[:3])
        rec = obj.get(nail_maker.PROP)
        check(f"{obj.name}: records what made it", rec is not None and rec["shape"] == "ALMOND"
              and abs(rec["length_mm"] - 8.0) < 1e-6 and len(rec["nails"]) == 10)
    check("the status bar says what was made", "10 fingernails and 10 toenails" in msg or r == {"FINISHED"}, msg)

    def nail_points(obj, d):
        names = {vg.index: vg.name for vg in obj.vertex_groups}
        return [v.index for v in obj.data.vertices if names[v.groups[0].group] == d.last]

    rest_f = evaluated_points(fingers)
    rest_t = evaluated_points(toes)
    near = []
    for obj, pts in ((fingers, rest_f), (toes, rest_t)):
        for d in NM.digits(obj == fingers, obj == toes):
            idx = nail_points(obj, d)
            joint = np.array(arm.matrix_world @ arm.data.bones[d.last].head_local)
            near.append(float(np.linalg.norm(pts[idx] - joint, axis=1).max()) * mm_unit)
    check("every nail sits at its digit's tip (within 45 mm of its last joint)", max(near) < 45.0,
          f"{max(near):.1f} mm at most")
    tree = skin_tree(body)
    inside, deep = outside(tree, np.concatenate([rest_f, rest_t]), mm_unit)
    check("at rest, no nail goes under the skin, the next toe's included (0.05 mm at most)", deep < 0.05,
          f"{inside} under, {deep:.3f} mm deepest")

    # posed: every finger curled and every toe bent down, at its last two joints, towards the palm or the sole
    rest_pose = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    for d in NM.digits():
        a = arm.data.bones[d.last]
        along = (a.tail_local - a.head_local).normalized()
        back = (a.head_local - arm.data.bones[d.palm_side].head_local) if d.palm_side else Vector((0, 0, 1))
        back = (back - along * back.dot(along)).normalized()
        axis = back.cross(along).normalized()                   # turns along towards the palm side
        for j in (d.before, d.last):
            pb = arm.pose.bones[j]
            turn = Matrix.Rotation(np.radians(CURL_DEGREES), 4, axis)
            pb.matrix = Matrix.Translation(pb.head) @ turn @ Matrix.Translation(-pb.head) @ pb.matrix
            bpy.context.view_layer.update()
            axis = turn.to_3x3() @ axis
    posed_f = evaluated_points(fingers)
    rigid, moved = 0.0, 0.0
    for d in NM.digits(True, False):
        idx = nail_points(fingers, d)
        pb = arm.pose.bones[d.last]
        m = np.array(arm.matrix_world @ pb.matrix @ arm.data.bones[d.last].matrix_local.inverted()
                     @ arm.matrix_world.inverted())
        want = rest_f[idx] @ m[:3, :3].T + m[:3, 3]
        rigid = max(rigid, float(np.abs(posed_f[idx] - want).max()) * mm_unit)
        moved = max(moved, float(np.linalg.norm(posed_f[idx] - rest_f[idx], axis=1).max()) * mm_unit)
    check("posed, each fingernail moves with its last joint and never stretches", rigid < 1e-3 and moved > 5.0,
          f"{rigid:.2e} mm off, moved up to {moved:.1f} mm")
    # each nail against its own digit's tip: curled toes also press on each other, which no nail can help
    tip_weights = nail_maker._weights(body, sorted(tips))
    own, others = [], []
    tree = skin_tree(body)
    for obj in (fingers, toes):
        pts = evaluated_points(obj)
        for d in NM.digits(obj == fingers, obj == toes):
            names = [d.last] + [b.name for b in arm.data.bones[d.last].children_recursive]
            member = sum(tip_weights.get(n, 0.0) for n in names)
            n, deep = outside(skin_tree(body, np.asarray(member) > 0.5), pts[nail_points(obj, d)], mm_unit)
            own.append((deep, n, d.key))
            n, deep = outside(tree, pts[nail_points(obj, d)], mm_unit)
            if n:
                others.append(f"{d.key} {n} ({deep:.2f} mm)")
    deep, n, key = max(own)
    check("posed, every nail stays above its own finger or toe (0.05 mm at most under)", deep < 0.05,
          f"{key}: {n} under, {deep:.3f} mm")
    print("   posed, under any skin (the next toe's included):", ", ".join(others) or "none")
    for pb in arm.pose.bones:
        pb.matrix_basis = rest_pose[pb.name]
    bpy.context.view_layer.update()

    # again: the same objects, the fingernails' material kept, the toenails left as they were
    mine = bpy.data.materials.new("My Polish")
    fingers.data.materials[0] = mine
    toes_before = np.array([v.co[:] for v in toes.data.vertices])
    fingers_name, fingers_ptr = fingers.name, fingers.as_pointer()
    count = len(bpy.data.objects)
    r, msg = run(arm, armature=arm.name, digits="FINGERS", shape="SQUARE", length_mm=2.0, thickness_mm=0.5,
                 curve=0.0)
    again = nail_maker.nails_of(arm, "FINGERS")
    check("making the fingernails again replaces them in the same object", r == {"FINISHED"}
          and again.as_pointer() == fingers_ptr and again.name == fingers_name and len(bpy.data.objects) == count, msg)
    check("its own material is kept", again.data.materials[0] == mine)
    check("its record says the new shape", again[nail_maker.PROP]["shape"] == "SQUARE")
    check("the toenails are left as they were",
          np.allclose(np.array([v.co[:] for v in toes.data.vertices]), toes_before))
    check("no mesh left behind", not [m for m in bpy.data.meshes if m.users == 0 and "nails" in m.name.lower()])
    short = evaluated_points(again)
    reach = []
    for d in NM.digits(True, False):
        idx = nail_points(again, d)
        joint = np.array(arm.matrix_world @ arm.data.bones[d.last].head_local)
        reach.append(float(np.linalg.norm(short[idx] - joint, axis=1).max()) * mm_unit)
    check("shorter nails reach less far", max(reach) < max(near), f"{max(reach):.1f} mm, were {max(near):.1f} mm")

    # packed nails made again: the old material, on the new nails' own UV map, not the atlas without its UV map
    from mfb.blender import garment_atlas as GA
    GA.pack(bpy.context, [again], size=256, maps=("base",))
    check("the fingernails are packed", GA.record(again) is not None and again.data.materials[0] != mine)
    r, msg = run(arm, armature=arm.name, digits="FINGERS", shape="SQUARE", length_mm=2.0)
    check("Make Nails on packed nails gives back their own material, one UV map and no atlas record",
          r == {"FINISHED"} and again.data.materials[:] == [mine] and len(again.data.uv_layers) == 1
          and GA.record(again) is None, f"{[m.name for m in again.data.materials]}, {msg}")

    # Export to Unreal: Selected Meshes Only and Body Only
    exported = export_ue.export_unreal(bpy.context, arm, out / "export", animation=False, dna=False,
                                       selected=[fingers, toes], skeleton="BODY")
    fbx = next((exported.directory / f for f in exported.files if str(f).lower().endswith(".fbx")), None)
    check("Export to Unreal writes the nails, Body Only, with no warning about them",
          fbx is not None and fbx.exists() and not [w for w in exported.warnings if "nail" in w.lower()],
          f"{exported.written}, {exported.warnings}")
    check("Body Only keeps every nail's joint",
          all(export_ue.lost_weights(o, arm, export_ue.body_joints(arm)) == 0 for o in (fingers, toes)))
    reset_scene()
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    back = [o for o in meshes if "nail" in o.name.lower()]
    groups = {vg.name for o in back for vg in o.vertex_groups}
    unweighted = sum(1 for o in back for v in o.data.vertices if not v.groups)
    want = {d.last for d in NM.digits()}
    check("the FBX read back holds the two nail meshes, skinned to the nails' joints",
          len(back) == 2 and len(meshes) == 2 and groups == want and unweighted == 0
          and all(any(m.type == "ARMATURE" for m in o.modifiers) for o in back),
          f"{[o.name for o in meshes]}, {len(groups)} groups, {unweighted} unweighted")
except Exception:
    traceback.print_exc()
    check("the test ran to the end", False)

failed = results.count(False)
print(f"{len(results) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)

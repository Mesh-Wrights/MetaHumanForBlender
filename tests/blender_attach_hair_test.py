"""Headless test of Attach Hair (groom/attach.py) on assembled characters.

blender -b --factory-startup --python tests/blender_attach_hair_test.py -- <ArchetypeDNA folder> <out folder> \
    [template head .dna with blend shapes]

1. The archetype head and body (one skeleton): hair over the whole head and a patch on the chest are attached with
   Grows From: Auto. Checks: each goes to the right skin, the hair stays where it was, the modifier comes first, a
   "Surface Deform" modifier of the hair's own is turned off (and back on by Detach); the roots stay on the skin, on
   the same spot, when the body turns the head and the face board opens the jaw; Viewport Strands shows a share in
   the viewport only; Export Groom writes the hair at rest while the face and body are posed, and turns the
   modifiers back on; Detach puts back the parent, surface and Rest Position; refusals change nothing.
2. With a template head that has blend shapes: the face board raises the brows and opens the jaw (blend shapes and
   joints together) and the body rig turns the head: the roots stay on their spot. Also how long a frame takes.
"""
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, faceboard, rig  # noqa: E402
from mfb.blender import meshio as MIO  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import hair_attach as H  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.groom import attach as A  # noqa: E402
from mfb.groom import export as gexport  # noqa: E402

folder, out, *rest = sys.argv[sys.argv.index("--") + 1:]
template = rest[0] if rest else ""
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
TOL = 1e-4          # 0.1 mm: a root on its spot of the skin (characters assembled in metres)


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def world_mesh(obj, evaluated=True) -> tuple[np.ndarray, np.ndarray]:
    """(points in world space, loop triangles) of the mesh, posed (evaluated) or at rest."""
    if evaluated:
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
    else:
        ev, me = obj, obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    if evaluated:
        ev.to_mesh_clear()
    return H.transform(np.array(obj.matrix_world), co.reshape(-1, 3)), tris.reshape(-1, 3)


def make_hair(name, mesh_obj, pick, count, seg=6, length=0.03, seed=1):
    """A hair Curves object of `count` strands rooted on random spots of `mesh_obj` at rest, on the triangles whose
    centre `pick` accepts, growing along the triangle's normal. Returns (object, triangles, barycentric weights)."""
    pts, tris = world_mesh(mesh_obj, evaluated=False)
    centres = pts[tris].mean(axis=1)
    ok = np.flatnonzero(pick(centres))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(ok, size=count, replace=len(ok) < count)
    bary = rng.dirichlet((2.0, 2.0, 2.0), size=count)
    corners = pts[tris[chosen]]
    roots = np.einsum("nk,nkj->nj", bary, corners)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    t = np.linspace(0.0, length, seg)
    points = roots[:, None, :] + normal[:, None, :] * t[None, :, None]
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([seg] * count)
    cd.position_data.foreach_set("vector", points.astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    return obj, tris[chosen], bary


def roots_world(hair) -> np.ndarray:
    ev = hair.evaluated_get(bpy.context.evaluated_depsgraph_get())
    c = ev.data
    off = np.empty(len(c.curves) + 1, np.int64)
    c.curve_offset_data.foreach_get("value", off)
    p = np.empty(len(c.points) * 3)
    c.position_data.foreach_get("vector", p)
    return H.transform(np.array(ev.matrix_world), p.reshape(-1, 3)[off[:-1]])


def follow(hair, mesh_obj, tris, bary):
    """(the largest distance of a root from its own spot on the posed skin, from the posed skin anywhere, the largest
    distance a spot moved from rest) in scene units. A root on more than one triangle at rest (on an edge, or where two
    parts of the skin touch, as closed lips) can grow from either: it is left out of the spot, and must still be on
    the skin."""
    posed, all_tris = world_mesh(mesh_obj)
    rest_pts, _ = world_mesh(mesh_obj, evaluated=False)
    spot = np.einsum("nk,nkj->nj", bary, posed[tris])
    at_rest = np.einsum("nk,nkj->nj", bary, rest_pts[tris])
    roots = roots_world(hair)
    tree = BVHTree.FromPolygons(posed.tolist(), all_tris.tolist(), all_triangles=True)
    skin = max((tree.find_nearest(p)[3] for p in roots.tolist()), default=0.0)
    rest_tree = BVHTree.FromPolygons(rest_pts.tolist(), all_tris.tolist(), all_triangles=True)
    one = np.array([len(rest_tree.find_nearest_range(p, 1e-5)) <= 1 for p in at_rest.tolist()])
    moved = np.linalg.norm(spot - at_rest, axis=1)
    off = np.linalg.norm(roots - spot, axis=1)[one]
    print(f"   {hair.name}: {int((~one).sum())} roots on more than one triangle; off their spot > 0.1 mm: "
          f"{int((off > TOL).sum())} of {len(off)}")
    return float(off.max()), float(skin), float(moved.max())


def select(objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def run(op, objs, **kw):
    select(objs)
    try:
        return getattr(bpy.ops.mfb, op)(**kw)
    except RuntimeError as e:
        print("   refused:", str(e).strip().splitlines()[-1])
        return {"CANCELLED"}


def state(hair):
    return (hair.parent, hair.data.surface, len(hair.modifiers), A.PROP_ATTACH in hair)


def set_gui(arm, board, values: dict):
    names = read_dna(rig.head_dna_path(arm), blend_shapes=False).definition.gui_control_names
    gui = faceboard.read_gui(board)
    gui[:] = 0.0
    for k, v in values.items():
        gui[names.index(k)] = v
    faceboard.write_gui(board, gui)
    bpy.context.view_layer.update()
    rig.update_rig(arm, force=True)


def turn(arm, bones: dict):
    for name, deg in bones.items():
        pb = arm.pose.bones[name]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler([math.radians(d) for d in deg])
    bpy.context.view_layer.update()


def rest_pose(arm):
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()


reset_scene()
mfb.register()
scene = bpy.context.scene
check("this Blender has what Attach Hair needs", A.unsupported() == "", A.unsupported())

# =========================================================================== 1. archetype head and body
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="AH", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
board = res["face_board"]
head = bind.character_mesh(arm, "head")
body = bind.character_mesh(arm, "body")
check("the LOD 0 head and body are the skins", A.skins(arm) == {"HEAD": head, "BODY": body},
      f"{head.name}, {body.name}")

neck = arm.matrix_world @ arm.data.bones["neck_01"].head_local
scalp, s_tris, s_bary = make_hair("Scalp", head, lambda c: c[:, 2] > neck.z + 0.02, 600)
chest_c = arm.matrix_world @ arm.data.bones["spine_04"].head_local
chest, c_tris, c_bary = make_hair("Chest", body, lambda c: np.linalg.norm(c - np.array(chest_c), axis=1) < 0.15, 200)
# a hair with Blender's own surface deform (as Curves > Surface sets up in Blender 5): Attach turns it off
own = bpy.data.node_groups.new("Surface Deform", "GeometryNodeTree")
own.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
own.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gi, go, dn = own.nodes.new("NodeGroupInput"), own.nodes.new("NodeGroupOutput"), own.nodes.new(A.DEFORM_NODE)
own.links.new(gi.outputs[0], dn.inputs[0])
own.links.new(dn.outputs[0], go.inputs[0])
m = scalp.modifiers.new("Surface Deform", "NODES")
m.node_group = own
check("Blender's own surface deform modifier counts as one", A.deforms_on_surface(m) and A.own_modifier(scalp) is None)
scalp_world = roots_world(scalp)

# --- refusals change nothing
before = (state(scalp), state(chest), head.add_rest_position_attribute)
check("nothing selected: refused", run("groom_attach", []) == {"CANCELLED"})
check("only the character selected: refused", run("groom_attach", [arm]) == {"CANCELLED"})
check("a rig that isn't a character: refused", run("groom_attach", [scalp], armature=board.name) == {"CANCELLED"})
check("refusals change nothing", (state(scalp), state(chest), head.add_rest_position_attribute) == before)

# --- attach
r = run("groom_attach", [scalp, chest, arm], skin="AUTO")
check("Attach Hair runs", r == {"FINISHED"}, r)
check("scalp hair goes to the head, chest hair to the body",
      scalp.get(A.PROP_ATTACH, {}).get("skin") == "HEAD" and chest.get(A.PROP_ATTACH, {}).get("skin") == "BODY")
check("surface and UV map set", scalp.data.surface == head and chest.data.surface == body
      and scalp.data.surface_uv_map == "UVMap" and chest.data.surface_uv_map == "UVMap")
check("Rest Position on for both skins", head.add_rest_position_attribute and body.add_rest_position_attribute)
check("parented to its skin", scalp.parent == head and chest.parent == body)
check("the modifier comes first, Blender's own is off", A.own_modifier(scalp) == scalp.modifiers[0]
      and not scalp.modifiers["Surface Deform"].show_viewport and not scalp.modifiers["Surface Deform"].show_render)
moved = np.abs(roots_world(scalp) - scalp_world).max()
check("at rest the hair stays where it was", moved < 1e-5, f"{moved * 1000:.4f} mm")
uv = np.empty(len(scalp.data.curves) * 2)
scalp.data.attributes[A.UV_ATTR].data.foreach_get("vector", uv)
check("every strand has a UV on the head", np.all((uv >= 0) & (uv <= 1)) and np.ptp(uv) > 0.1)
items = {it.obj for it in scene.mfb_groom.items}
check("attached hair is in the Groom Exporter list", {scalp, chest} <= items)
check("attaching again is fine (one modifier)", run("groom_attach", [scalp, arm], skin="HEAD") == {"FINISHED"}
      and sum(m.type == "NODES" and A.own_modifier(scalp) == m for m in scalp.modifiers) == 1
      and len(scalp.modifiers) == 2)

# --- the body turns the head, the face board opens the jaw
turn(arm, {"neck_01": (10, 0, 15), "neck_02": (5, 0, 10), "head": (-15, 10, 20), "spine_04": (0, 0, 10)})
own_spot, skin, travel = follow(scalp, head, s_tris, s_bary)
check("body pose: scalp roots stay on their spot", own_spot < TOL and skin < TOL,
      f"{own_spot * 1000:.3f} mm from the spot, {skin * 1000:.3f} mm from the skin; skin moved {travel * 100:.1f} cm")
check("body pose: the head did move", travel > 0.02)
own_spot, skin, travel = follow(chest, body, c_tris, c_bary)
check("body pose: chest roots stay on their spot", own_spot < TOL and skin < TOL,
      f"{own_spot * 1000:.3f} mm; skin moved {travel * 100:.1f} cm")
shut, _ = world_mesh(head)
set_gui(arm, board, {"CTRL_C_jaw.ty": 1.0})
opened, head_tris = world_mesh(head)
jaw_moves = np.linalg.norm(opened - shut, axis=1)[head_tris].min(axis=1) > 0.003     # triangles the jaw moves
own_spot, skin, travel = follow(scalp, head, s_tris, s_bary)
check("jaw open + body pose: scalp roots stay on their spot", own_spot < TOL and skin < TOL,
      f"{own_spot * 1000:.3f} mm")
# beard: hair under the mouth, attached now that the face is posed: Attach measures the head at rest
beard, b_tris, b_bary = make_hair("Beard", head, lambda c: jaw_moves, 200, seed=3)
check("the beard grows where the jaw moves", jaw_moves.sum() > 50, f"{int(jaw_moves.sum())} triangles")
check("Attach with the face posed", run("groom_attach", [beard, arm], skin="AUTO") == {"FINISHED"}
      and beard.get(A.PROP_ATTACH, {}).get("skin") == "HEAD")
own_spot, skin, travel = follow(beard, head, b_tris, b_bary)
check("jaw open: beard roots stay on their spot", own_spot < TOL and skin < TOL,
      f"{own_spot * 1000:.3f} mm from the spot; skin moved {travel * 1000:.1f} mm")
check("jaw open: the chin did move", travel > 0.005, f"{travel * 1000:.1f} mm")

# --- Viewport Strands
A.share_socket(A.node_group()).default_value = 0.25
shown = len(scalp.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.curves)
check("Viewport Strands 25%: about a quarter shown", 0.15 * 600 < shown < 0.35 * 600, f"{shown} of 600")

# --- Export Groom writes the hair at rest while posed, all strands
for i in scene.mfb_groom.items:
    i.include = i.obj in (scalp, chest)
abc = out / "attached.abc"
posed_roots = roots_world(scalp)
r = bpy.ops.mfb.groom_export(filepath=str(abc))
check("Export Groom runs", r == {"FINISHED"} and abc.exists())
check("modifiers back on after export", A.own_modifier(scalp).show_viewport and A.own_modifier(chest).show_viewport)
check("the hair is still posed after export", np.abs(roots_world(scalp) - posed_roots).max() < 1e-6)
before_objs = set(bpy.data.objects)
bpy.ops.wm.alembic_import(filepath=str(abc))
new = [o for o in bpy.data.objects if o not in before_objs and o.type == "CURVES"]
bpy.context.view_layer.update()
counts = sorted(len(o.data.curves) for o in new)
check("every strand exported (Viewport Strands is for the viewport only)", counts == [200, 600], counts)
got = next((o for o in new if len(o.data.curves) == 600), None)
if got is not None:
    off = np.empty(601, np.int64)
    got.data.curve_offset_data.foreach_get("value", off)
    p = np.empty(len(got.data.points) * 3)
    got.data.position_data.foreach_get("vector", p)
    file_roots = H.transform(np.array(got.matrix_world), p.reshape(-1, 3)[off[:-1]]) / 100.0
    err = np.abs(file_roots - scalp_world).max()
    check("the groom is written at rest, not posed", err < 1e-4, f"{err * 1000:.3f} mm from rest")
for o in new:
    bpy.data.objects.remove(o)
A.share_socket(A.node_group()).default_value = 1.0
check("Viewport Strands 100%: all shown",
      len(scalp.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.curves) == 600)

# --- Detach
set_gui(arm, board, {})
rest_pose(arm)
check("Detach with nothing attached selected: refused", run("groom_detach", [arm]) == {"CANCELLED"})
check("Detach the scalp", run("groom_detach", [scalp]) == {"FINISHED"})
check("parent, surface and modifiers put back", scalp.parent is None and scalp.data.surface is None
      and A.own_modifier(scalp) is None and A.PROP_ATTACH not in scalp
      and scalp.modifiers["Surface Deform"].show_viewport and scalp.modifiers["Surface Deform"].show_render)
check("the hair stays where it is", np.abs(roots_world(scalp) - scalp_world).max() < 1e-4)
check("Rest Position stays on while the beard is attached to the head", head.add_rest_position_attribute)
check("Detach the rest", run("groom_detach", [beard, chest]) == {"FINISHED"})
check("Rest Position off again on both skins", not head.add_rest_position_attribute
      and not body.add_rest_position_attribute)

# --- what the hair had before, under another name now, or gone
old_parent = bpy.data.objects.new("Stand", None)
old_skin = bpy.data.objects.new("Cap", head.data.copy())
for o in (old_parent, old_skin):
    scene.collection.objects.link(o)
chest.parent, chest.data.surface = old_parent, old_skin
check("Attach hair that has a parent and a surface", run("groom_attach", [chest, arm], skin="HEAD") == {"FINISHED"}
      and chest.parent == head and chest.data.surface == head)
old_parent.name, old_skin.name = "Stand renamed", "Cap renamed"
check("renamed since: Detach gives both back", run("groom_detach", [chest]) == {"FINISHED"}
      and chest.parent == old_parent and chest.data.surface == old_skin, (chest.parent, chest.data.surface))
run("groom_attach", [chest, arm], skin="HEAD")
kept = chest[A.PROP_ATTACH].to_dict()
chest[A.PROP_ATTACH] = {k: v for k, v in kept.items() if not k.endswith("_ob")}
check("attached in a file from before (names only): both back too", run("groom_detach", [chest]) == {"FINISHED"}
      and chest.parent == old_parent and chest.data.surface == old_skin)
run("groom_attach", [chest, arm], skin="HEAD")
bpy.data.objects.remove(old_skin)
select([old_parent])
bpy.ops.object.delete()
notes = []
check("deleted since: Detach says so, and leaves the hair without", A.detach([chest], notes) == 1 and len(notes) == 1
      and "Stand renamed" in notes[0] and "Cap renamed" in notes[0] and chest.parent is None
      and chest.data.surface is None, notes)

# =========================================================================== 2. a head with blend shapes
if template and Path(template).exists():
    res2 = assemble(AssembleOptions(head_dna=template, name="BS", materials=False))
    arm2 = res2["armatures"]["head"]
    board2 = res2["face_board"]
    head2 = bind.character_mesh(arm2, "head")
    check("template head has shape keys", head2.data.shape_keys is not None
          and len(head2.data.shape_keys.key_blocks) > 100)
    check("two characters selected: refused", run("groom_attach", [scalp, arm, arm2]) == {"CANCELLED"}
          and A.PROP_ATTACH not in scalp)
    brows = {n: 1.0 for n in ("CTRL_L_brow_raiseIn.ty", "CTRL_R_brow_raiseIn.ty", "CTRL_L_brow_raiseOut.ty",
                              "CTRL_R_brow_raiseOut.ty", "CTRL_C_jaw.ty")}
    still, _ = world_mesh(head2)
    set_gui(arm2, board2, brows)
    posed2, tris2 = world_mesh(head2)
    face_moves = np.linalg.norm(posed2 - still, axis=1)[tris2].min(axis=1) > 0.002   # brows, jaw and around
    set_gui(arm2, board2, {})
    face_hair, f_tris, f_bary = make_hair("Face", head2, lambda c: face_moves, 3000, seg=8, seed=5)
    check("Attach to the head with blend shapes", run("groom_attach", [face_hair, arm2], skin="HEAD")
          == {"FINISHED"})
    set_gui(arm2, board2, brows)
    keys = head2.data.shape_keys.key_blocks
    on = sum(1 for k in keys[1:] if k.value > 0.1)
    check("the face board drives blend shapes", on > 0, f"{on} keys over 0.1")
    neckb = [b for b in ("neck_01", "neck_02", "head") if b in arm2.pose.bones]
    turn(arm2, {b: (8, 5, 12) for b in neckb})
    own_spot, skin, travel = follow(face_hair, head2, f_tris, f_bary)
    check("blend shapes + joints: roots stay on their spot", own_spot < TOL and skin < TOL,
          f"{own_spot * 1000:.3f} mm from the spot, {skin * 1000:.3f} mm from the skin; skin moved "
          f"{travel * 100:.1f} cm")
    # blend shapes only: no joint moves the spot, so the roots move with the shape keys alone
    rest_pose(arm2)
    for k in keys[1:]:
        k.value = 0.0
    basis = MIO.key_positions(keys[0], np.float64)
    big = max(keys[1:], key=lambda k: float(np.abs(MIO.key_positions(k, np.float64) - basis).max()))
    big.value = 1.0
    arm2[rig.PROP_EDITING] = "head"                  # hold the live rig still while setting a key by hand
    bpy.context.view_layer.update()
    own_spot, skin, travel = follow(face_hair, head2, f_tris, f_bary)
    check(f"one blend shape alone ({big.name}): roots stay on their spot", own_spot < TOL,
          f"{own_spot * 1000:.3f} mm; skin moved {travel * 1000:.1f} mm")
    del arm2[rig.PROP_EDITING]
    # speed: a frame with the live rig and 3,000 strands of 8 points
    set_gui(arm2, board2, brows)
    dg = bpy.context.evaluated_depsgraph_get()
    t = time.perf_counter()
    for i in range(5):
        keys[1].value = 0.1 * (i % 2)
        dg.update()
        roots_world(face_hair)
    with_hair = (time.perf_counter() - t) / 5
    A.own_modifier(face_hair).show_viewport = False
    t = time.perf_counter()
    for i in range(5):
        keys[1].value = 0.1 * (i % 2)
        dg.update()
        roots_world(face_hair)
    without = (time.perf_counter() - t) / 5
    A.own_modifier(face_hair).show_viewport = True
    print(f"   frame: {with_hair * 1000:.1f} ms with the hair following, {without * 1000:.1f} ms without")
    check("following 3,000 strands costs little a frame", with_hair - without < 0.25,
          f"{(with_hair - without) * 1000:.1f} ms more")
else:
    print("[SKIP] no template head with blend shapes given")

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

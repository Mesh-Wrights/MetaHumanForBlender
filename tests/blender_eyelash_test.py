"""Headless test of the Eyelash Maker (groom/eyelash.py):
blender -b --factory-startup --python tests/blender_eyelash_test.py -- <archetype folder> <out> [--render]

Assembles the archetype head, makes eyelashes and checks: they grow from the lid edges (where the head's own lash mesh
starts), point out of the eyes, are longer and denser toward the outer corner, sit in the Groom Exporter as their own
group "Eyelashes", stay where they are at rest and close with the blink without going into the eyeball. Made again,
they replace the last ones; Remove gives back what Make changed. A refusal changes nothing. --render writes pictures of
the lashes open and closed into <out>, for looking at.
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU  # noqa: E402
from mfb.blender import meshio as MIO  # noqa: E402
from mfb.blender import rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.ctx import set_mode  # noqa: E402
from mfb.core import eyelash as E  # noqa: E402
from mfb.groom import eyelash as EL  # noqa: E402
from mfb.groom import export as gexport  # noqa: E402
from mfb.groom import ui as gui  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
folder, out = args[0], Path(args[1])
RENDER = "--render" in args
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def make():
    try:
        return bpy.ops.mfb.make_eyelashes()
    except RuntimeError as exc:                 # a refusal, in a background run
        print("  refused:", exc)
        return {"CANCELLED"}


def evaluated_points(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    return MIO.read(ev.data.position_data, "vector", 3, np.float64)


def head_tree(head, evaluated=True):
    """A BVH of the head's surface in its own space: as it shows (posed), or at rest."""
    if evaluated:
        ev = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
    else:
        me = head.data
    me.calc_loop_triangles()
    tree = BVHTree.FromPolygons(MIO.positions(me, np.float64).tolist(), MIO.triangles(me).tolist())
    if evaluated:
        ev.to_mesh_clear()
    return tree


class _Layout:
    """Stands in for a panel's layout: records each property drawn, and fails on one that doesn't exist."""

    def __init__(self, drawn):
        self.drawn = drawn

    def prop(self, data, name, **_kw):
        if not hasattr(data, name):
            raise AttributeError(name)
        self.drawn.append(name)
        return self

    def operator(self, idname, **_kw):
        self.drawn.append(idname)
        return _Op()

    def __getattr__(self, _name):
        return lambda *a, **k: self


class _Op:
    pass


def draw_panel():
    drawn = []
    EL.MFB_PT_groom_eyelashes.draw(type("P", (), {"layout": _Layout(drawn)})(), bpy.context)
    return drawn


def render(name, head, eye):
    """Pictures of the left eye (`eye`: its centre in the head's space) from the front, the side and three quarters."""
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = 800, 600
    sc.display.shading.color_type = "MATERIAL"
    cam = sc.camera or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if cam.name not in sc.collection.objects:
        sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.045
    centre = head.matrix_world @ Vector((eye[0], eye[1] - 0.012, eye[2]))
    for view, way in (("front", Vector((0, -1, 0))), ("side", Vector((1, 0, 0))), ("quarter", Vector((1, -1.2, 0.3)))):
        cam.location = centre + way.normalized() * 0.3
        cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"eyelash_{name}_{view}.png")
        bpy.ops.render.render(write_still=True)


try:
    scan = scan_folder(folder)
    sc = bpy.context.scene
    st = sc.mfb_eyelash

    # --- refused with no character: nothing made
    try:
        EL.pick_character(bpy.context)
        check("no character: refused", False)
    except EL.Refused as exc:
        check("no character: refused, saying what to do", "assemble one" in str(exc), str(exc))

    res = assemble(AssembleOptions(head_dna=scan.head, body_dna="", name="EL", materials=False))
    arm = res["armatures"]["head"]
    head = EL.head_of(arm)
    lash_mesh = next(o for o in arm.children if o.type == "MESH" and o.data.name.startswith("eyelashes_lod0"))
    bpy.context.view_layer.objects.active = head
    check("the character is found from its head", EL.pick_character(bpy.context) == arm)

    drawn = draw_panel()
    check("the Eyelash Maker panel sits in the Groom Exporter and draws its settings and buttons",
          EL.MFB_PT_groom_eyelashes.bl_parent_id == "MFB_PT_groom" and "mfb.make_eyelashes" in drawn
          and "mfb.remove_eyelashes" in drawn and {"style", "upper_count", "lower_curl", "spread", "inner", "outer",
                                                    "peak", "hide_mesh"} <= set(drawn), drawn)

    # --- the lid edges
    lids = EL.read_lids(arm, head)
    check("four lid edges, upper and lower of each eye", [(l.side, l.lid) for l in lids]
          == [("l", "up"), ("l", "low"), ("r", "up"), ("r", "low")])
    left_eye = lids[0].eye_centre
    check("the left lids go with the character's left eyeball (+X)", left_eye[0] > 0.02 and lids[2].eye_centre[0] < -0.02,
          f"{left_eye[0]:.4f}, {lids[2].eye_centre[0]:.4f}")
    check("each eye's edges run from the inner corner (near the nose) to the outer one",
          all(abs(l.points[0, 0]) < abs(l.points[-1, 0]) for l in lids))
    check("the eyeballs are about 12.8 mm across in radius", all(11e-3 < l.eye_radius < 14e-3 for l in lids),
          ", ".join(f"{l.eye_radius * 1000:.1f}" for l in lids))

    # --- make
    r = make()
    lashes = EL.lashes_of(arm)
    check("Make Eyelashes finishes and makes one Curves object", r == {"FINISHED"} and lashes is not None
          and lashes.type == "CURVES", r)
    s = EL.settings_of(st)
    n_expected = 2 * (s.upper.count + s.lower.count)
    curves = lashes.data
    check("as many lashes as the counts say, both eyes", len(curves.curves) == n_expected,
          f"{len(curves.curves)} of {n_expected}")
    check("parented to the head, in its space", lashes.parent == head and np.allclose(
        np.array(lashes.matrix_world), np.array(head.matrix_world), atol=1e-6))
    mod = next((m for m in lashes.modifiers if m.type == "NODES"), None)
    check("attached: surface the head with its UVMap, root UVs, Deform Curves on Surface, Rest Position",
          curves.surface == head and curves.surface_uv_map == "UVMap" and curves.attributes.get(EL.UV_ATTR) is not None
          and mod is not None and any(n.bl_idname == EL.DEFORM_NODE for n in mod.node_group.nodes)
          and head.add_rest_position_attribute)
    check("the head's own lash mesh is hidden", lash_mesh.hide_get() and lash_mesh.hide_render)
    items = [it for it in sc.mfb_groom.items if it.obj == lashes]
    check("listed in the Groom Exporter as group 'Eyelashes'", len(items) == 1 and items[0].group_name == "Eyelashes"
          and items[0].include and not items[0].guides, [(it.group_id, it.group_name) for it in items])

    pts = MIO.read(curves.position_data, "vector", 3, np.float64)
    k = int(s.points)
    strands = pts.reshape(-1, k, 3)
    roots = strands[:, 0]
    rest = head_tree(head, evaluated=False)
    on_skin = np.array([rest.find_nearest(p)[3] for p in roots])
    check("roots on the head's skin", on_skin.max() < 5e-5, f"at most {on_skin.max() * 1000:.3f} mm off")
    lm = lash_mesh.data
    lm.calc_loop_triangles()
    lash_tree = BVHTree.FromPolygons(MIO.positions(lm, np.float64).tolist(), MIO.triangles(lm).tolist())
    to_mesh = np.array([lash_tree.find_nearest(p)[3] for p in roots])
    check("roots where the head's own lash mesh starts", np.median(to_mesh) < 0.5e-3 and to_mesh.max() < 2.5e-3,
          f"median {np.median(to_mesh) * 1000:.2f} mm, at most {to_mesh.max() * 1000:.2f} mm")
    reach_mine = np.linalg.norm(strands[:, -1] - strands[:, 0], axis=1)
    check("lashes as long as the settings say", 0.3 * s.upper.length * 1e-3 < reach_mine.max() < 1.3 * s.upper.length * 1e-3,
          f"longest reach {reach_mine.max() * 1000:.1f} mm")

    order = np.repeat(np.arange(4), [s.upper.count, s.lower.count] * 2)
    seg = np.linalg.norm(np.diff(strands, axis=1), axis=2).sum(1)
    upper, lower = seg[order % 2 == 0], seg[order % 2 == 1]
    check("upper lashes longer than lower ones", upper.mean() > 1.3 * lower.mean(),
          f"{upper.mean() * 1000:.1f} / {lower.mean() * 1000:.1f} mm")
    up_l = strands[order == 0]
    span = np.abs(up_l[:, 0, 0])
    inner = span < np.quantile(span, 0.25)
    outer = span > np.quantile(span, 0.75)
    check("longer toward the outer corner than at the inner one", seg[order == 0][outer].mean()
          > 1.3 * seg[order == 0][inner].mean(),
          f"{seg[order == 0][inner].mean() * 1000:.1f} -> {seg[order == 0][outer].mean() * 1000:.1f} mm")
    fwd = (strands[:, -1] - strands[:, 0])[:, 1]
    check("every lash points out of the face (-Y)", (fwd < 0).mean() > 0.97, f"{(fwd < 0).mean() * 100:.0f} %")
    tip_up = strands[order == 0][:, -1, 2] - strands[order == 0][:, 0, 2]
    tip_down = strands[order == 1][:, -1, 2] - strands[order == 1][:, 0, 2]
    check("upper lashes curl up, lower ones down", np.median(tip_up) > 0 and np.median(tip_down) < 0,
          f"{np.median(tip_up) * 1000:.1f} / {np.median(tip_down) * 1000:.1f} mm")
    gap = E.clearance(E.Lashes(np.full(len(strands), k), pts, np.zeros(len(pts)),
                               np.zeros((len(strands), 2)), order.astype(np.int32)), lids)
    check("no lash goes into the eyeball at rest", gap.min() > 0, f"closest {gap.min() * 1000:.2f} mm")
    ev = evaluated_points(lashes)
    check("at rest the attached lashes stay where they were made", np.abs(ev - pts).max() < 1e-5,
          f"{np.abs(ev - pts).max():.2e}")
    if RENDER:
        lash_mesh.hide_render = False
        render("open", head, left_eye)
        lash_mesh.hide_render = True
        render("open_strands", head, left_eye)

    # --- the blink
    blink = {rig.raw_attr_name(c): 1.0 for c in ("CTRL_expressions.eyeBlinkL", "CTRL_expressions.eyeBlinkR")}
    XU._set_raw(arm, blink)
    bpy.context.view_layer.update()
    shut = evaluated_points(lashes)
    moved = (shut - pts).reshape(-1, k, 3)[:, 0]
    up_drop = -moved[order % 2 == 0][:, 2]
    check("the upper lashes come down with the lids", np.median(up_drop) > 3e-3,
          f"roots down {np.median(up_drop) * 1000:.1f} mm (median)")
    posed = head_tree(head)
    off = np.array([posed.find_nearest(p)[3] for p in shut.reshape(-1, k, 3)[:, 0]])
    check("closed, the roots stay on the lids' skin", off.max() < 0.3e-3, f"at most {off.max() * 1000:.3f} mm off")
    gap_shut = E.clearance(E.Lashes(np.full(len(strands), k), shut, np.zeros(len(pts)), np.zeros((len(strands), 2)),
                                    order.astype(np.int32)), lids)
    check("closed, no lash goes into the eyeball", gap_shut.min() > 0, f"closest {gap_shut.min() * 1000:.2f} mm")
    if RENDER:
        render("closed", head, left_eye)
    XU._set_raw(arm, {})
    bpy.context.view_layer.update()
    back = evaluated_points(lashes)
    check("open again, back where they were", np.abs(back - pts).max() < 1e-5, f"{np.abs(back - pts).max():.2e}")

    # --- export
    gs = sc.mfb_groom
    path = out / "eyelashes.abc"
    rep = gexport.export_grooms(bpy.context, gui.entries_from_settings(gs), str(path), gui.options_from_settings(gs))
    g = next((g for g in rep.grooms if g["group_name"] == "Eyelashes"), None)
    check("Export Groom writes the lashes as group 'Eyelashes'", path.exists() and g is not None
          and g["strands"] == n_expected, rep.grooms)

    # --- made again: the same object, the list's settings kept
    items[0].group_id = 7
    st.style = "LONG"
    s2 = EL.settings_of(st)
    r = make()
    again = [o for o in bpy.data.objects if o.type == "CURVES" and EL.PROP in o]
    check("made again: one lashes object, now as the new style says", r == {"FINISHED"} and again == [lashes]
          and len(lashes.data.curves) == 2 * (s2.upper.count + s2.lower.count),
          f"{len(again)} objects, {len(lashes.data.curves)} lashes")
    items = [it for it in sc.mfb_groom.items if it.obj == lashes]
    check("made again: its Groom Exporter row keeps the group ID set there", len(items) == 1 and items[0].group_id == 7,
          [(it.group_id, it.group_name) for it in items])
    check("no curves data left behind", len(bpy.data.hair_curves) == 1, len(bpy.data.hair_curves))
    st.seed = 3
    a = MIO.read(lashes.data.position_data, "vector", 3, np.float64)
    make()
    b = MIO.read(lashes.data.position_data, "vector", 3, np.float64)
    st.seed = 0
    make()
    c = MIO.read(lashes.data.position_data, "vector", 3, np.float64)
    st.seed = 3
    make()
    d = MIO.read(lashes.data.position_data, "vector", 3, np.float64)
    check("the same seed gives the same lashes, another seed others", np.array_equal(b, d) and not np.array_equal(c, d)
          and a.shape == b.shape)

    # --- refusals change nothing
    st.upper_count = st.lower_count = 0
    before = MIO.read(lashes.data.position_data, "vector", 3, np.float64)
    r = make()
    check("Count 0 on both lids: refused, the lashes stay", r == {"CANCELLED"} and np.array_equal(
        before, MIO.read(lashes.data.position_data, "vector", 3, np.float64)))
    st.style = "NATURAL"
    set_mode(head, "EDIT")
    r = make()
    check("the head in Edit Mode: refused, the lashes stay", r == {"CANCELLED"} and np.array_equal(
        before, MIO.read(lashes.data.position_data, "vector", 3, np.float64)))
    set_mode(head, "OBJECT")

    # --- remove
    r = bpy.ops.mfb.remove_eyelashes()
    check("Remove: the lashes are gone", r == {"FINISHED"} and EL.lashes_of(arm) is None
          and not any(o.type == "CURVES" for o in bpy.data.objects))
    check("Remove: the lash mesh shows again and Rest Position is off", not lash_mesh.hide_get()
          and not lash_mesh.hide_render and not head.add_rest_position_attribute)
    check("Remove: out of the Groom Exporter's list", not any(it.obj for it in sc.mfb_groom.items))
    try:
        r = bpy.ops.mfb.remove_eyelashes()
    except RuntimeError:
        r = {"CANCELLED"}
    check("Remove with no lashes: says so", r == {"CANCELLED"})

    # --- Hide Lash Mesh off
    st.hide_mesh = False
    make()
    check("Hide Lash Mesh off: the lash mesh stays shown", not lash_mesh.hide_get())
    st.hide_mesh = True
    make()
    check("Hide Lash Mesh on again: hidden", lash_mesh.hide_get())
    bpy.ops.mfb.remove_eyelashes()
    check("and shown after Remove", not lash_mesh.hide_get())

    # --- a LOD's collection unticked in the Outliner: its lash mesh isn't in the view layer, where Blender can't hide it
    reset_scene()
    sc = bpy.context.scene
    layer = bpy.context.view_layer
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna="", name="EX", materials=False, blend_shapes=False,
                                   lods={0, 1}))
    arm = res["armatures"]["head"]
    lash0, lash1 = (next(o for o in arm.children if o.type == "MESH" and o.data.name.startswith(f"eyelashes_lod{i}"))
                    for i in (0, 1))

    def layer_collections(lc):
        yield lc
        for child in lc.children:
            yield from layer_collections(child)

    lod1 = next(lc for lc in layer_collections(layer.layer_collection) if lc.collection.get("mfb_lod") == 1)

    def shows(m):
        """(hidden in the viewport, or None outside the view layer; out of renders)"""
        return (m.hide_get() if layer.objects.get(m.name) == m else None, m.hide_render)

    def pick():
        for o in layer.objects:
            o.select_set(o == arm)
        layer.objects.active = arm

    lod1.exclude = True
    layer.update()
    check("LOD 1's lash mesh is not in the view layer", shows(lash1) == (None, False) and shows(lash0) == (False, False),
          (shows(lash0), shows(lash1)))
    pick()
    r = make()
    lashes = EL.lashes_of(arm)
    check("a LOD's collection unticked: Make Eyelashes finishes, and the lashes are in the Groom Exporter's list",
          r == {"FINISHED"} and lashes is not None and [it.obj for it in sc.mfb_groom.items] == [lashes], r)
    check("... the lash mesh in the view layer is hidden, the other one kept out of renders",
          shows(lash0) == (True, True) and shows(lash1) == (None, True), (shows(lash0), shows(lash1)))
    lod1.exclude = False                            # ticked again while the lashes are there
    layer.update()
    pick()
    r = make()
    check("ticked again, made again: both lash meshes are hidden", r == {"FINISHED"}
          and shows(lash0) == (True, True) and shows(lash1) == (True, True), (shows(lash0), shows(lash1)))
    lod1.exclude = True                             # and unticked before Remove
    layer.update()
    pick()
    try:
        r = bpy.ops.mfb.remove_eyelashes()
    except RuntimeError as exc:
        r = str(exc).strip()[-200:]
    check("unticked again: Remove Eyelashes finishes and both lash meshes render again",
          r == {"FINISHED"} and EL.lashes_of(arm) is None and shows(lash0) == (False, False)
          and shows(lash1) == (None, False), (r, shows(lash0), shows(lash1)))
    lod1.exclude = False
    layer.update()
    check("... and LOD 1's lash mesh shows when its collection is ticked again", shows(lash1) == (False, False),
          shows(lash1))
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

"""Hat Hair: a copy of a groom that fits under a hat, hood or helmet. The maths is in core/hat_hair.py; here the
selection, the surface queries and the copy.

Select the hair Curves objects and the hat (a mesh), click Hat Hair: each hair gets a copy, `<hair>_hat`, with the
strands inside the hat pressed under it and the rest falling as before. The scalp is the mesh the hair grows from
(its Surface), or a second selected mesh. The original is left as it was and hidden; the copy is listed in the Groom
Exporter, not ticked, to export on its own for the outfit.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, PointerProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core import hat_hair as H
from . import export as gexport

SUFFIX = "_hat"
PROP_GROW = "mfb_grow"  # grow.PROP_GROW
RAY_START_MM = 2.0      # rays to the hat start this far under the skin, so a hat lying on it is still found


POSED_MM = 1.0          # hair that moves with the skin by more than this is posed: the copy would keep the pose


class Refused(Exception):
    """Hat Hair can't run: the message says why and what to do. Nothing was changed."""


def mm_per_unit(context) -> float:
    return (float(context.scene.unit_settings.scale_length) or 1.0) * 1000.0


# ---------------------------------------------------------------- what is selected


def pick(context):
    """(hair objects, hat, scalp or None) from the selection. The hat is the selected mesh that isn't a hair's
    surface; with two such meshes, the active one is the hat and the other the scalp."""
    sel = list(context.selected_objects)
    hairs = [o for o in sel if o.type == "CURVES"]
    meshes = [o for o in sel if o.type == "MESH"]
    if not hairs:
        raise Refused("Select the hair (Curves objects) and the hat, then click Hat Hair")
    if not meshes:
        raise Refused("Select the hat too: a mesh object, with the hair")
    surfaces = {h.data.surface for h in hairs if h.data.surface is not None}
    others = [m for m in meshes if m not in surfaces]
    active = context.view_layer.objects.active
    scalp = None
    if len(others) == 1:
        hat = others[0]
        rest = [m for m in meshes if m is not hat]
        scalp = rest[0] if len(rest) == 1 else None
    elif len(others) == 2 and active in others:
        hat = active
        scalp = next(m for m in others if m is not hat)
    elif not others:
        raise Refused(f"{meshes[0].name} is the mesh the hair grows from. Select the hat too")
    else:
        raise Refused("Select one hat. With a head that isn't the hair's surface selected too, click the hat last "
                      "so it is the active object")
    for h in hairs:
        head = scalp or h.data.surface
        if head is None or head.type != "MESH":
            raise Refused(f"{h.name} has no surface mesh to grow from: set its Surface (Object Data properties) to "
                          "the head, or select the head too")
        if head is hat:
            raise Refused(f"{hat.name} is the mesh {h.name} grows from: select the hat, not the head")
        if len(h.data.curves) == 0:
            raise Refused(f"{h.name} has no strands")
    return hairs, hat, scalp


# ---------------------------------------------------------------- meshes and queries, in world space


def _triangles(context, obj):
    """(points (V, 3), triangles (T, 3)) of an evaluated mesh object, in world space."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        co = np.zeros(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
        mw = np.array(ev.matrix_world, np.float64)
    finally:
        ev.to_mesh_clear()
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    if np.linalg.det(mw[:3, :3]) < 0:                     # a mirrored object: keep the triangles wound outward
        tris = tris.reshape(-1, 3)[:, ::-1]
    return co, tris.reshape(-1, 3)


def _tree(points, tris):
    return BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True)


def scalp_for(context, head, hat_tree, mm: float):
    """(core Scalp, query, ray) for core.measure: a head mesh, and the hat over it."""
    pts, tris = _triangles(context, head)
    if not len(tris):
        raise Refused(f"{head.name} has no faces to grow hair from")
    tris = H.outward(pts, tris)
    scalp = H.Scalp(pts, tris)
    tree = _tree(pts, tris)
    start = RAY_START_MM / mm
    reach = H.MAX_ROOM_MM / mm + start

    def query(points):
        q = np.zeros((len(points), 3))
        tri = np.zeros(len(points), np.int64)
        for i, p in enumerate(points):
            loc, _n, idx, _d = tree.find_nearest(Vector(p))
            q[i], tri[i] = loc, idx
        return q, tri

    def ray(origins, normals):
        out = np.full(len(origins), np.inf)
        for i, (p, n) in enumerate(zip(origins, normals)):
            loc, _n, _idx, dist = hat_tree.ray_cast(Vector(p - n * start), Vector(n), reach)
            if loc is not None:
                out[i] = dist - start
        return out
    return scalp, query, ray


# ---------------------------------------------------------------- the hair and its copy


def _baked(obj) -> bool:
    """Whether the hair's shown strands come from modifiers (Blender's hair node groups, Attach Hair...)."""
    return any(m.show_viewport for m in obj.modifiers)


def read_strands(context, obj):
    """(sizes (C,), points (P, 3) world) of the hair as shown: what Export Groom exports."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    c = ev.data
    offsets = np.zeros(len(c.curves) + 1, np.int64)
    c.curve_offset_data.foreach_get("value", offsets)
    co = np.zeros(len(c.points) * 3, np.float64)
    c.position_data.foreach_get("vector", co)
    mw = np.array(ev.matrix_world, np.float64)
    return np.diff(offsets), co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


_KEYS = {"FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
         "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, np.float32),
         "FLOAT2": ("vector", 2, np.float32), "FLOAT_COLOR": ("color", 4, np.float32),
         "BYTE_COLOR": ("color", 4, np.float32), "QUATERNION": ("value", 4, np.float32),
         "INT32_2D": ("value", 2, np.int32), "INT16_2D": ("value", 2, np.int32),
         "FLOAT4X4": ("value", 16, np.float32)}


def _copy_attributes(src, dst) -> list[str]:
    """Every point and curve attribute of Curves `src` onto `dst` (same counts), but positions and Blender's own
    hidden ones. Returns the names of those it can't copy."""
    left = []
    for a in src.attributes:
        if a.name.startswith(".") or a.name == "position" or a.domain not in {"POINT", "CURVE"}:
            continue
        try:
            b = dst.attributes.get(a.name)
            if b is None or b.data_type != a.data_type or b.domain != a.domain:
                if b is not None:
                    dst.attributes.remove(b)
                b = dst.attributes.new(a.name, a.data_type, a.domain)
            if a.data_type == "STRING":
                for x, y in zip(a.data, b.data):
                    y.value = x.value
                continue
            key, width, dtype = _KEYS[a.data_type]
            buf = np.zeros(len(a.data) * width, dtype)
            a.data.foreach_get(key, buf)
            b.data.foreach_set(key, buf)
        except (KeyError, RuntimeError, TypeError, AttributeError):
            left.append(a.name)
    return left


def _bake(context, obj, name: str):
    """A new Curves datablock holding the hair as shown, its modifiers applied: (curves, attributes left out)."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    src = ev.data
    offsets = np.zeros(len(src.curves) + 1, np.int64)
    src.curve_offset_data.foreach_get("value", offsets)
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves(np.diff(offsets).tolist())
    left = _copy_attributes(src, cd)
    co = np.zeros(len(src.points) * 3, np.float32)
    src.position_data.foreach_get("vector", co)
    cd.position_data.foreach_set("vector", co)
    orig = obj.data
    cd.surface, cd.surface_uv_map = orig.surface, orig.surface_uv_map
    for m in orig.materials:
        cd.materials.append(m)
    return cd, left


def _posed(context, hairs, mm: float) -> list[str]:
    """The hair objects that show away from where they were made: they move with a posed character."""
    def points():
        return [read_strands(context, h)[1] for h in hairs]
    with gexport.every_strand(hairs):
        shown = points()
        with gexport.as_made(hairs):
            rest = points()
    return [h.name for h, a, b in zip(hairs, shown, rest)
            if a.shape == b.shape and len(a) and np.linalg.norm(a - b, axis=1).max() * mm > POSED_MM]


def make_copy(context, hair, world, hidden=None, held=()):
    """`<hair>_hat`: a copy of the hair object with the strands at `world` (P, 3); without the strands `hidden`
    (C,) bool if given. Linked where the hair is. `held`: the names of modifiers turned off while the hair is read
    (gexport.as_made), which the copy keeps, on. Returns (copy, notes)."""
    notes = []
    name = hair.name + SUFFIX
    if _baked(hair):
        data, left = _bake(context, hair, name)
        if left:
            notes.append(f"{hair.name}: attributes not copied: {', '.join(left)}")
    else:
        data = hair.data.copy()
        data.name = name
    copy = hair.copy()
    copy.data = data
    copy.name = name
    if _baked(hair):
        for m in [m for m in copy.modifiers if m.name not in held]:
            copy.modifiers.remove(m)                        # their work is in the copy's strands now
    for name in held:
        copy.modifiers[name].show_viewport = True
    if PROP_GROW in copy:
        del copy[PROP_GROW]                                 # growing the style again replaces the hair, not this copy
    mw = np.array(hair.matrix_world, np.float64)
    local = (np.asarray(world, np.float64) - mw[:3, 3]) @ np.linalg.inv(mw[:3, :3]).T
    data.position_data.foreach_set("vector", local.astype(np.float32).ravel())
    if hidden is not None and hidden.any():
        data.remove_curves(indices=np.flatnonzero(hidden).tolist())
    data.update_tag()
    for coll in hair.users_collection or [context.scene.collection]:
        coll.objects.link(copy)
    return copy, notes


def _list_copy(context, hair, copy) -> None:
    """List the copy in the Groom Exporter with the original's group, not ticked: exported with the original into
    one file, the two would make one groom."""
    from . import ui as gui
    s = context.scene.mfb_groom
    gui.refresh(context)                                    # makes the rows anew: look for them after it
    orig = next((it for it in s.items if it.obj == hair), None)
    it = next((it for it in s.items if it.obj == copy), None)
    if it is None:
        return
    it.include = False
    if orig is not None:
        it.group_id, it.group_name, it.guides = orig.group_id, orig.group_name, orig.guides


# ---------------------------------------------------------------- the run


def run(context, hairs, hat, scalp_obj, opts: H.Options, remove_hidden: bool):
    """Hat Hair on each hair. Returns ([(hair, copy, core result, removed)], notes). Refused if no hair is under the
    hat, or if hair is posed with its character (a groom is made at rest): nothing is made then."""
    posed = _posed(context, hairs, mm_per_unit(context))
    if posed:
        raise Refused(f"{', '.join(posed)} moves with the posed character, and the copy would keep the pose: put the "
                      f"character (and the hat) at rest first")
    shown = {h.name: [m.name for m in h.modifiers if m.show_viewport] for h in hairs}
    with gexport.as_made(hairs):
        held = {h.name: [n for n in shown[h.name] if not h.modifiers[n].show_viewport] for h in hairs}
        done, notes = _run(context, hairs, hat, scalp_obj, opts, remove_hidden, held)
    for hair, copy, _res, _removed in done:
        _list_copy(context, hair, copy)
        hair.hide_set(True)
    for o in context.selected_objects:
        o.select_set(False)
    for _hair, copy, _res, _removed in done:
        copy.select_set(True)
    context.view_layer.objects.active = done[0][1]
    return done, notes


def _run(context, hairs, hat, scalp_obj, opts: H.Options, remove_hidden: bool, held: dict):
    mm = mm_per_unit(context)
    wm = context.window_manager
    hat_pts, hat_tris = _triangles(context, hat)
    if not len(hat_tris):
        raise Refused(f"{hat.name} has no faces")
    hat_tree = _tree(hat_pts, hat_tris)
    scalps = {}
    done, notes = [], []
    wm.progress_begin(0, 100)
    try:
        work = []
        for k, hair in enumerate(hairs):
            head = scalp_obj or hair.data.surface
            if head.name not in scalps:
                scalps[head.name] = scalp_for(context, head, hat_tree, mm)
            scalp, query, ray = scalps[head.name]
            sizes, points = read_strands(context, hair)

            def progress(x, k=k):
                wm.progress_update(int(100 * (k + x) / len(hairs)))
            res = H.flatten(points, sizes, query, ray, scalp, mm, opts, progress)
            if not res.pressed.any():
                notes.append(f"none of {hair.name} is under {hat.name}")
                continue
            work.append((hair, sizes, res))
        if not work:
            raise Refused(f"Nothing to press: {'; '.join(notes)}. Is the hat on the head, over the hair?")
        for hair, sizes, res in work:
            hidden = res.hidden if remove_hidden else None
            if hidden is not None and hidden.all():
                notes.append(f"every strand of {hair.name} is under the hat: kept them all, as a groom needs "
                             "strands")
                hidden = None
            copy, more = make_copy(context, hair, res.points, hidden, held[hair.name])
            notes += more + [f"{hair.name}: {n}" for n in res.notes]
            done.append((hair, copy, res, int(hidden.sum()) if hidden is not None else 0))
    finally:
        wm.progress_end()
    return done, notes


def message(done, hat) -> str:
    parts = []
    for hair, copy, res, removed in done:
        text = f"{copy.name}: {int(res.pressed.sum())} of {len(res.pressed)} strands pressed under {hat.name}"
        if removed:
            text += f", {removed} hidden ones removed"
        short = float(res.shortened.max(initial=0.0))
        if short > 0.01:
            text += f", up to {100 * short:.0f}% shorter where tips stay under it"
        parts.append(text)
    names = ", ".join(h.name for h, *_ in done)
    return (f"Made {'; '.join(parts)}. {names} hidden; to export a copy, tick only it in the Groom Exporter list")


# ---------------------------------------------------------------- the interface

_GAP = dict(name="Gap", default=H.GAP_MM, min=0.0, soft_max=10.0, precision=2,
            description="Room left between the hair and the inside of the hat, in mm")
_SHORTEN = dict(name="Shorten Up To", default=0.0, min=0.0, max=100.0, subtype="PERCENTAGE",
                description="How much shorter a strand may come out. At 0 the length the hat takes comes back "
                            "under the brim, and more hair hangs below it; at 100 every strand keeps its tip where "
                            "it was")
_BEND = dict(name="Bend Length", default=H.BEND_MM, min=1.0, soft_max=200.0,
             description="Below the brim, how far along a strand (mm) the move under the hat fades out")
_REMOVE = dict(name="Remove Hidden Strands", default=True,
               description="Leave out the strands that are wholly under the hat: no one sees them, and the groom "
                           "is lighter")


class MFB_HatHairSettings(bpy.types.PropertyGroup):
    gap_mm: FloatProperty(**_GAP)
    shorten: FloatProperty(**_SHORTEN)
    bend_mm: FloatProperty(**_BEND)
    remove_hidden: BoolProperty(**_REMOVE)


class MFB_OT_groom_hat_hair(bpy.types.Operator):
    """Make a copy of the selected hair that fits under the selected hat, hood or helmet: strands inside it are
    pressed down under it and the rest falls as before. The original stays as it is"""
    bl_idname = "mfb.groom_hat_hair"
    bl_label = "Hat Hair"
    bl_options = {"REGISTER", "UNDO"}

    gap_mm: FloatProperty(**_GAP)
    shorten: FloatProperty(**_SHORTEN)
    bend_mm: FloatProperty(**_BEND)
    remove_hidden: BoolProperty(**_REMOVE)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        try:
            hairs, hat, scalp = pick(context)
            opts = H.Options(gap_mm=self.gap_mm, shorten=self.shorten / 100.0, bend_mm=self.bend_mm)
            done, notes = run(context, hairs, hat, scalp, opts, self.remove_hidden)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for n in notes:
            self.report({"WARNING"}, n)
        self.report({"INFO"}, message(done, hat))
        return {"FINISHED"}


class MFB_PT_groom_hat_hair(bpy.types.Panel):
    bl_label = "Hat Hair"
    bl_idname = "MFB_PT_groom_hat_hair"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.mfb_hat_hair
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Select the hair and the hat, hood or helmet")
        col = layout.column()
        col.prop(s, "gap_mm")
        col.prop(s, "shorten")
        col.prop(s, "bend_mm")
        col.prop(s, "remove_hidden")
        op = layout.operator(MFB_OT_groom_hat_hair.bl_idname, icon="MOD_SHRINKWRAP")
        op.gap_mm, op.shorten, op.bend_mm, op.remove_hidden = s.gap_mm, s.shorten, s.bend_mm, s.remove_hidden


CLASSES = (MFB_HatHairSettings, MFB_OT_groom_hat_hair, MFB_PT_groom_hat_hair)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hat_hair = PointerProperty(type=MFB_HatHairSettings)


def unregister():
    del bpy.types.Scene.mfb_hat_hair
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

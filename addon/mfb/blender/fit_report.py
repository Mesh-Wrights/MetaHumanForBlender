"""Fit Report (Expression Editor, Neutral Pose tab): how far the head's neutral lies from a reference mesh.

For each vertex of the face region (core.fit.face_region, or the head's "MFB Fit Region" vertex group when it has
one), the distance to the nearest point on the reference's surface, in mm. The head is read at its Basis (its
neutral, whatever pose the face shows), the reference as it shows (modifiers included), both in world space. The
median, 90th percentile, maximum and vertex count go to the status line and the operator report, and are stored on
the armature (`mfb_fit_report`). Optionally, the distances colour the head (`MFB Fit Distance`, a point colour
attribute that Export to Unreal leaves out). Distances are converted with the scene's unit scale, so a character
assembled in metres or in centimetres reports the same mm.
"""
from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core import fit as F
from . import expression_ui as XU

REGION_GROUP = "MFB Fit Region"
COLOUR_ATTR = F.COLOUR_ATTR
PROP_COLOURS = F.PROP_COLOURS
PROP_REPORT = "mfb_fit_report"


def _region(head, mesh) -> tuple[np.ndarray, str]:
    """The vertices measured, and what they are: the head's region vertex group (weight 0.5 or more) if it has
    one, else the face region of its DNA mesh's UVs."""
    group = head.vertex_groups.get(REGION_GROUP)
    if group is None:
        return F.face_region(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs,
                             mesh.faces), "face region"
    out = np.zeros(len(head.data.vertices), bool)
    gi = group.index
    for v in head.data.vertices:
        for g in v.groups:
            if g.group == gi and g.weight >= 0.5:
                out[v.index] = True
    return out, f"vertex group {REGION_GROUP}"


def _head_and_mesh(arm):
    """(head LOD 0 object, its DNA mesh), or (None, why): no head, several (a duplicate still parented to the rig),
    one whose topology changed, or one in Edit Mode (its edits aren't in the mesh until it leaves)."""
    head, mi, why = XU._target_head(arm, shapes=False)
    if head is None:
        return None, why
    if head.mode == "EDIT" or head.data.is_editmode:
        return None, f"{head.name} is in Edit Mode: switch to Object Mode first"
    return head, XU._dna(arm).meshes[mi]


def metres_per_unit(context) -> float:
    """Metres in one Blender unit: 1 for a character assembled in metres, 0.01 in centimetres."""
    return float(context.scene.unit_settings.scale_length) or 1.0


def not_shown(context, obj) -> str:
    """Why the view layer doesn't evaluate the object, or "". An object it doesn't evaluate keeps its original
    data and its last placement: without modifiers, and where its parent was before it last moved. The view
    layer's own list is asked first: right after an exclusion, the dependency graph may still hold its last
    evaluation."""
    if context.view_layer.objects.get(obj.name) != obj:
        return f"{obj.name} isn't in the view layer: include its collection (its checkbox in the Outliner)"
    if obj.hide_viewport or not obj.evaluated_get(context.evaluated_depsgraph_get()).is_evaluated:
        return (f"{obj.name} isn't evaluated in the view layer: turn off Disable in Viewports (its monitor icon in "
                f"the Outliner)")
    return ""


def in_view_layer(context, obj) -> bool:
    """Whether the view layer holds and evaluates the object (not_shown)."""
    return not not_shown(context, obj)


def reference_tree(context, obj) -> BVHTree | None:
    """A BVH tree of a mesh object's surface as it shows (modifiers included), in world space, or None without
    faces or outside the view layer (in_view_layer)."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    if not ev.is_evaluated:
        return None
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        if not len(me.loop_triangles):
            return None
        co = np.zeros(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        m = np.array(ev.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
        return BVHTree.FromPolygons(co.tolist(), tris.reshape(-1, 3).tolist(), all_triangles=True)
    finally:
        ev.to_mesh_clear()


def distances_mm(tree: BVHTree, points, metres_per_unit: float = 1.0) -> np.ndarray:
    """Distance (mm) from each world-space point to the nearest point of the tree's surface, a triangle's inside
    as much as its corners."""
    out = np.empty(len(points))
    for i, p in enumerate(np.asarray(points, np.float64)):
        hit = tree.find_nearest(Vector(p))
        out[i] = hit[3] * metres_per_unit * 1000.0 if hit[0] is not None else np.nan
    return out


def remove_colours(me) -> None:
    """Remove the colour attribute the Fit Report made on a mesh (core.fit.owned_colours), and its record: no
    other."""
    if me.get(PROP_COLOURS) is None:
        return
    attr = F.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    del me[PROP_COLOURS]
    me.pop(F.PROP_COLOURS_SUM, None)


def _paint(head, d_all, full_mm) -> None:
    me = head.data
    remove_colours(me)
    attr = me.color_attributes.new(COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    me[PROP_COLOURS] = attr.name
    attr.data.foreach_set("color", F.ramp(d_all, full_mm).ravel())
    me[F.PROP_COLOURS_SUM] = F.colours_digest(attr)
    me.color_attributes.active_color = attr
    me.update()


def _unpaint(head) -> None:
    if head.data.get(PROP_COLOURS) is not None:
        remove_colours(head.data)
        head.data.update()


def measure(context, arm, ref, tree: BVHTree | None = None) -> str:
    """Measure the head of `arm` against the mesh `ref` (its surface already read, when `tree` is given), store the
    report on the armature and colour the head as the editor's settings say. Returns the status line; raises
    XU._Refused when it can't be measured."""
    st = XU._st(context)
    head, mesh = _head_and_mesh(arm)
    if head is None:
        raise XU._Refused(mesh)
    if ref is None or ref.type != "MESH":
        raise XU._Refused("Pick a reference mesh in the field next to Fit Report")
    if ref == head:
        raise XU._Refused(f"{ref.name} is the head itself; pick another mesh")
    region, what = _region(head, mesh)
    if not region.any():
        raise XU._Refused(f"The {what} holds no vertex")
    why = not_shown(context, head) or not_shown(context, ref)    # else a stale placement would be measured
    if why:
        raise XU._Refused(why)
    tree = tree or reference_tree(context, ref)
    if tree is None:
        raise XU._Refused(f"{ref.name} has no faces to measure against")
    points = XU._world(head, XU._basis_coords(head))
    d_all = np.full(len(points), np.nan)
    d_all[region] = distances_mm(tree, points[region], metres_per_unit(context))
    s = F.summary(d_all[region])
    arm[PROP_REPORT] = {"reference": ref.name, "region": what, **s}
    if st.fit_colours:
        _paint(head, d_all, st.fit_full_mm)
    else:
        _unpaint(head)
    return (f"Fit to {ref.name}: median {s['median_mm']:.2f} mm, p90 {s['p90_mm']:.2f} mm, "
            f"max {s['max_mm']:.2f} mm over {s['count']} vertices ({what})")


class MFB_OT_fit_report(bpy.types.Operator):
    """Measure how far the head's neutral lies from the reference mesh: the distance from each vertex of the face
    region (or the head's MFB Fit Region vertex group) to the nearest point of the reference's surface, in mm"""
    bl_idname = "mfb.expr_fit_report"
    bl_label = "Fit Report"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        st = XU._st(context)
        try:
            st.status = measure(context, XU._arm(context), st.fit_reference)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_fit_region(bpy.types.Operator):
    """Put the face region the Fit Report measures into a vertex group on the head, MFB Fit Region, to paint it:
    while the group exists, the report measures its vertices (weight 0.5 or more). Delete the group to go back to
    the face region"""
    bl_idname = "mfb.expr_fit_region"
    bl_label = "Region to Vertex Group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        head, mesh = _head_and_mesh(XU._arm(context))
        if head is None:
            self.report({"ERROR"}, mesh)
            return {"CANCELLED"}
        old = head.vertex_groups.get(REGION_GROUP)
        if old is not None:
            head.vertex_groups.remove(old)
        region = F.face_region(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs, mesh.faces)
        group = head.vertex_groups.new(name=REGION_GROUP)
        group.add(np.flatnonzero(region).tolist(), 1.0, "REPLACE")
        self.report({"INFO"}, f"{head.name}: {REGION_GROUP} holds the face region's {int(region.sum())} vertices")
        return {"FINISHED"}


CLASSES = (MFB_OT_fit_report, MFB_OT_fit_region)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Hidden Skin (Character Assembler > Bind to Body): mark the body skin an outfit covers, for Unreal to remove.

Find Covered Skin looks out from each vertex of the LOD 0 body, along its normal and in two rings around it
(core.hidden_skin.cone). The vertex is covered when its normal meets one of the garments within Max Distance, and every
other direction meets one too, or the body itself first (in a fold). It looks from the skin, then from Start Depth
under it: a garment that goes under the skin counts too. One vertex alone among covered ones needs only the normal and
the narrow ring: in a hollow, a line of the wide ring can slip between skin and cloth. The garments are read as Export
to Unreal writes them: their own mesh, posed by the rig, without their other modifiers or the value of their shape keys.

A garment also has to belong to the skin looking at it: a bare hand next to the trousers isn't covered by them. That
is told with the character at rest, where the garments were fitted: there, the same point of the garment must be about
as near, and seen from its inner side (its outer side is the one the skin nearest to it faces).

The mark is a vertex group of the body (1 = hidden), fading in from the edge of the covered skin over Margin, to be
corrected in Weight Paint. The body records that group and the garments (`mfb_hidden_skin`). Export to Unreal then
writes the mask, `<name>_body_hidden_faces.png`, when every one of those garments is exported with all its vertices
skinned: without one of them, the skin it covered would be a hole.

Blender gives a vertex group no identity but its name, so a group can't be told from another made under its name after
it was deleted. The tool therefore removes the earlier mark's group only when asked to (Replace).
"""
from __future__ import annotations

import hashlib

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, StringProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core import hidden_skin as H
from ..core import penetration as P
from . import bind, export_ue, rig
from . import penetration as PB
from .fit_report import not_shown

GROUP = "MFB Hidden Skin"
# on the body: {"group": the vertex group's name, "written": the _digest of the weights the tool gave it, "garments":
# {"0": {"object": the garment, "shape": the _digest of its mesh, "place": its matrix relative to the rig}, ...}}
PROP_MARK = "mfb_hidden_skin"
SUFFIX = "_body_hidden_faces.png"
SIZE = 2048                           # a LOD 0 face of the body is about ten texels wide
GAP_MM = 0.1                          # how far above the skin to look from, so as not to meet that skin itself
REST_SLACK = 1.5                      # how much further than in the pose a garment may be at rest: cloth slides
MOVED_MM = 0.5                        # a garment is said to have moved on the rig when a vertex did by more than this

Refused = PB.Refused


# ---------------------------------------------------------------- the mark

def mark_of(body):
    """(vertex group, garments) of the mark on `body`, or None: no mark, or its vertex group was removed. A garment
    deleted since is None: the mark is a user of it, so one deleted in the interface stays in the file, in no scene."""
    record = body.get(PROP_MARK)
    if not hasattr(record, "keys") or "garments" not in record.keys():
        return None
    group = body.vertex_groups.get(str(record.get("group", "")))
    if group is None:
        return None
    garments = [g.get("object") for g in record["garments"].values()]
    return group, [o if o is not None and o.users_scene else None for o in garments]


def _digest(*arrays) -> str:
    return hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()


def _weights_digest(obj, group) -> str:
    """The _digest of a vertex group: each vertex's weight, -1 outside the group."""
    i = group.index
    return _digest(np.array([next((g.weight for g in v.groups if g.group == i), -1.0) for v in obj.data.vertices],
                            np.float32))


def _shape(obj) -> str:
    """The _digest of a garment's mesh: its vertices' own positions, and its triangles."""
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    return _digest(co, bind._triangles(obj))


def _place(obj, arm) -> np.ndarray:
    return np.linalg.pinv(np.array(arm.matrix_world, np.float64)) @ np.array(obj.matrix_world, np.float64)


def reshaped(body, arm, unit: float) -> list[str]:
    """The names of the mark's garments whose mesh changed since the skin was marked, or moved on the rig. `unit`:
    millimetres in a Blender unit."""
    out = []
    to_world = np.array(arm.matrix_world, np.float64)[:3, :3]
    for g in body[PROP_MARK]["garments"].values():
        obj = g["object"]
        co = np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get("co", co)
        shift = _place(obj, arm) - np.array(list(g["place"])).reshape(4, 4)
        moved = (co.reshape(-1, 3) @ shift[:3, :3].T + shift[:3, 3]) @ to_world.T
        if g["shape"] != _shape(obj) or np.linalg.norm(moved, axis=1).max() * unit > MOVED_MM:
            out.append(obj.name)
    return out


def _write_mark(body, arm, garments, mark, replace: bool) -> str:
    """Give the body a new mark, or none when `mark` is all 0. The earlier mark's vertex group is removed if `replace`,
    else it stays and its name is returned. The new group takes the next free name (GROUP, GROUP.001...)."""
    old, kept = mark_of(body), ""
    if old is not None:
        if replace:
            body.vertex_groups.remove(old[0])
        else:
            kept = old[0].name
    if PROP_MARK in body:
        del body[PROP_MARK]
    if mark.any():
        group = body.vertex_groups.new(name=GROUP)
        for v in np.flatnonzero(mark).tolist():
            group.add((v,), float(mark[v]), "REPLACE")
        body.vertex_groups.active = group
        body[PROP_MARK] = {"group": group.name, "written": _weights_digest(body, group), "garments": {
            str(i): {"object": o, "shape": _shape(o), "place": _place(o, arm).ravel().tolist()}
            for i, o in enumerate(garments)}}
    return kept


# ---------------------------------------------------------------- finding covered skin

def unweighted(obj, arm, joints=None) -> int:
    """How many vertices of a mesh would reach Unreal without weight: on no bone of the rig (of `joints` and the bones
    above them, for a Body Only export)."""
    names = {b.name for b in arm.data.bones} if joints is None else export_ue._with_parents(arm, joints)
    keep = {vg.index for vg in obj.vertex_groups if vg.name in names}
    return sum(1 for v in obj.data.vertices if not any(g.group in keep and g.weight > 0 for g in v.groups))


def _unfit(obj, arm, joints=None) -> str:
    """Why a garment hides no skin in Unreal, or doesn't follow the rig there, or ""."""
    if not len(obj.data.polygons):
        return f"{obj.name} has no faces"
    if not export_ue.skinned(obj, arm, strict=True):
        return f"{obj.name} isn't skinned to {arm.name} (an Armature modifier that uses vertex groups)"
    bare = unweighted(obj, arm, joints)
    if not bare:
        return ""
    return f"{bare} {'vertex' if bare == 1 else 'vertices'} of {obj.name} {'has' if bare == 1 else 'have'} no weight " \
           "on the exported bones"


class _Cloth:
    """The garments joined, as Export to Unreal writes them: points at rest and as the rig poses them, in world space,
    triangles."""

    def __init__(self, context, arm, garments):
        posed = arm.evaluated_get(context.evaluated_depsgraph_get())
        bones = list(arm.data.bones)
        world = np.array(arm.matrix_world, np.float64)
        try:
            inverse = np.linalg.inv(world)
        except np.linalg.LinAlgError:
            raise Refused(f"{arm.name} has a scale of zero: fix its transform first") from None
        matrices = np.array([world @ np.array(posed.pose.bones[b.name].matrix, np.float64)
                             @ np.linalg.inv(np.array(b.matrix_local, np.float64)) @ inverse for b in bones])
        index = {b.name: i for i, b in enumerate(bones)}
        rest, now, tris, base = [], [], [], 0
        for obj in garments:
            p = bind._world_points(obj)
            rest.append(p)
            now.append(H.pose(p, *bind._source_weights(obj, index), matrices))
            tris.append(bind._triangles(obj) + base)
            base += len(p)
        self.rest, self.points, self.tris = np.concatenate(rest), np.concatenate(now), np.concatenate(tris)


def _first(tree, origins, directions, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where rays first meet a tree's triangles: (which do within `limit`, how far, which triangle)."""
    cast = tree.ray_cast
    hits = [cast(Vector(o), Vector(d), limit) for o, d in zip(origins.tolist(), directions.tolist())]
    met = np.array([h[0] is not None for h in hits], bool)
    return met, np.array([h[3] if h[0] is not None else np.inf for h in hits]), \
        np.array([h[2] if h[0] is not None else 0 for h in hits], np.int64)


def covered(skin, rest, edges, cloth, start: float, reach: float, gap: float) -> np.ndarray:
    """(V,) bool: the vertices of the skin that the garments cover. `skin` and `rest`: the body (core.penetration.Skin)
    as it shows and at rest, with the same vertices and `edges` (E, 2); `cloth`: the garments (_Cloth); `start`,
    `reach`: Start Depth and Max Distance, in Blender units; `gap`: GAP_MM in them."""
    middle = (skin.points.min(axis=0) + skin.points.max(axis=0)) / 2.0        # the trees hold float32 positions
    rest_middle = (rest.points.min(axis=0) + rest.points.max(axis=0)) / 2.0

    def tree(points, tris):
        return BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True)
    garments, own_skin = tree(cloth.points - middle, cloth.tris), tree(skin.points - middle, skin.tris)
    nearest = tree(rest.points - rest_middle, rest.tris).find_nearest
    normals, rest_normals = P._unit(skin.vertex_normals), P._unit(rest.vertex_normals)
    on_skin, at_rest = skin.points - middle, rest.points - rest_middle

    def own_garment(v, d, height, limit):
        """Which of the vertices `v` meet a garment of theirs along `d`, looking from `height` over the skin, and how
        far from there they meet any."""
        met, far, tri = _first(garments, on_skin[v] + normals[v] * height, d[v], limit)
        u, corners = v[met], cloth.tris[tri[met]]
        where = on_skin[u] + normals[u] * height + d[u] * far[met, None] + middle
        bary = P.barycentric(where, *(cloth.points[corners[:, i]] for i in range(3)))
        # the same point of the garment at rest: seen from its inner side, and about as near
        a, b, c = (cloth.rest[corners[:, i]] - rest_middle for i in range(3))
        there, face = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c, np.cross(b - a, c - a)
        sight = there - at_rest[u] - rest_normals[u] * min(height, 0.0)
        near = [nearest(Vector(q)) for q in there.tolist()]
        corners = rest.tris[np.array([h[2] for h in near], np.int64)]         # smooth normals: a crease has two sides
        bary = P.barycentric(np.array([h[0] for h in near], np.float64).reshape(-1, 3),
                             *(at_rest[corners[:, i]] for i in range(3)))
        out = sum(bary[:, i, None] * rest_normals[corners[:, i]] for i in range(3))
        inner = (face * out).sum(axis=1) * (face * sight).sum(axis=1) > 0.0
        met[met] = inner & (np.linalg.norm(sight, axis=1) <= limit * REST_SLACK)
        return met, far

    dirs, cosines = H.cone(normals)

    def closed(left, which):
        """The vertices among `left` whose view is closed in each of the directions `which`."""
        for k in which:
            d, limit = dirs[k], max(reach - gap, 0.0) / cosines[k]             # Max Distance is from the skin
            hidden, far = own_garment(left, d, gap, limit)
            rows = np.flatnonzero(~hidden)
            hidden[rows], _ = own_garment(left[rows], d, -start, (reach + start) / cosines[k])  # one under the skin
            if k:                                    # around the normal, a fold of the body can close the view too
                rows = np.flatnonzero(~hidden)
                met, before, _ = _first(own_skin, on_skin[left[rows]] + normals[left[rows]] * gap, d[left[rows]], limit)
                hidden[rows] = met & (before < far[rows])
            left = left[hidden]
        return left
    looks = normals.any(axis=1) & rest_normals.any(axis=1)                     # a vertex in no face looks nowhere
    found = np.zeros(len(skin.points), bool)
    found[closed(np.flatnonzero(looks), range(len(dirs)))] = True
    open_ = np.zeros(len(found), np.int64)                                     # how many neighbours aren't covered
    for a, b in (edges.T, edges.T[::-1]):
        np.add.at(open_, a, ~found[b])
    lone = np.flatnonzero(looks & ~found & (open_ == 0))
    found[closed(lone, np.flatnonzero(cosines > H.WIDE))] = True
    return found


def find(context, arm, body, garments, start_mm: float, reach_mm: float, margin_mm: float) -> np.ndarray:
    """(V,) the mark for `body`: how much the garments hide each of its vertices, 0 to 1. Raises Refused; changes
    nothing."""
    co, tris, _ = PB.evaluated(context, body)
    if not PB.keeps_vertices(body, len(co)):
        raise Refused(f"{body.name}'s modifiers change or reorder its vertices: turn off those that aren't deformers in "
                      "the viewport")
    if not len(tris):
        raise Refused(f"{body.name} has no faces")
    unit = PB.mm_per_unit(context)
    groups = np.zeros(len(co), np.int64)
    rest_points = bind._world_points(body)
    skin, rest = P.Skin(co, tris, groups, 0.0), P.Skin(rest_points, tris, groups, 0.0)
    cloth = _Cloth(context, arm, garments)
    edges = np.empty(len(body.data.edges) * 2, np.int64)
    body.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    found = covered(skin, rest, edges, cloth, start_mm / unit, reach_mm / unit, GAP_MM / unit)
    # the skin stays at the neck, where the head's goes on
    return H.fade(rest_points, edges, found, skin.open, margin_mm / unit)


# ---------------------------------------------------------------- the mask

def _image(body, group) -> np.ndarray:
    me = body.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    loops, verts = np.empty(n * 3, np.int64), np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("vertices", verts)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    return H.mask(uv.reshape(-1, 2)[loops].reshape(-1, 3, 2), bind._group_mask(body, group.name)[verts].reshape(-1, 3),
                  SIZE)


def export_mask(arm, meshes, joints, path, unit: float) -> tuple[str, str]:
    """Write the mask for an export of `meshes` with `arm` (on `joints` only, for Body Only); `unit`: millimetres in a
    Blender unit. Returns (the file written, as the report names it, what to check in it or ""), or ("", why it isn't
    written): both empty when there is no mark."""
    body, why = PB._lod0([arm], "body")
    if body is None:
        marked = [o.name for o in arm.children if o.type == "MESH" and mark_of(o) is not None]
        return "", f"{', '.join(marked)} holds the mark, but {why or 'is not the LOD 0 body'}" if marked else ""
    found = mark_of(body)
    if found is None or not bind._group_mask(body, found[0].name).any():
        return "", ""
    group, garments = found
    if None in garments:
        return "", "a garment it was made with was deleted (run Find Covered Skin again)"
    missing = [o.name for o in garments if o not in meshes]
    if missing:
        return "", f"{', '.join(missing)} isn't in this export, and the skin it covers would be a hole"
    for obj in garments:
        why = _unfit(obj, arm, joints)
        if why:
            return "", f"{why}, and the skin it covers would be a hole"
    if not len(body.data.uv_layers):
        return "", f"{body.name} has no UV map"
    path.write_bytes(H.png(_image(body, group)))
    label = path.name
    if body[PROP_MARK].get("written") != _weights_digest(body, group):
        label += f" (from the vertex group {group.name}, changed by hand since Find Covered Skin)"
    changed = reshaped(body, arm, unit)
    return label, f"{', '.join(changed)} changed since the covered skin was marked: run Find Covered Skin again, or " \
                 f"check that {path.name} hides no skin left bare" if changed else ""


# ---------------------------------------------------------------- the operator

def _garments(context) -> tuple[list, list[str]]:
    """The selected meshes that can be garments, and why others were left out."""
    keep, notes = [], []
    for o in context.selected_objects:
        if o.type != "MESH":
            continue
        if bind._is_character_mesh(o):
            notes.append(f"{o.name} is a mesh of a character, not a garment")
        else:
            keep.append(o)
    return keep, notes


def _target(context, name: str) -> tuple:
    """(rig, its body, a text telling that body from any other) the dialog's Rig stands for; None, None, "none"
    without one."""
    arm = PB.rig_for(context, name, _garments(context)[0])
    body = PB._lod0([arm], "body")[0] if arm else None
    return arm, body, str(rig.owner_key(body)) if body else "none"


class MFB_OT_find_covered_skin(bpy.types.Operator):
    """Mark the body skin hidden by the selected garments (not see-through ones), for the mask Export to Unreal writes"""
    bl_idname = "mfb.find_covered_skin"
    bl_label = "Find Covered Skin"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body)",
                             options={"SKIP_SAVE"})
    distance: FloatProperty(name="Max Distance (mm)", default=50.0, min=0.1, soft_max=200.0,
                            description="How far from the skin a garment still covers it")
    depth: FloatProperty(name="Start Depth (mm)", default=5.0, min=0.0, soft_max=20.0,
                         description="How far under the skin to start looking: a tight garment that goes under the skin "
                                     "by less than this still covers it")
    margin: FloatProperty(name="Margin (mm)", default=10.0, min=0.0, soft_max=50.0,
                          description="The band of covered skin kept along the edge of the garments: the mark fades in "
                                      "across it")
    replace: BoolProperty(name="Replace", default=False, options={"SKIP_SAVE"},
                          description="Delete the vertex group of the earlier mark, with what was painted in it. Off: "
                                      "it stays, and the new mark takes the next free name")
    # what Replace was offered for, when the dialog opened: the body (_target), "" without a dialog, and the vertex
    # group of its mark. Two characters' marks usually have the same name, and Rig can be changed in the dialog
    opened_on: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    earlier: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm, body, self.opened_on = _target(context, self.armature)
        self.armature = arm.name if arm else ""
        old = mark_of(body) if body else None
        self.earlier = old[0].name if old else ""
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "distance")
        layout.prop(self, "depth")
        layout.prop(self, "margin")
        if self.earlier and _target(context, self.armature)[2] == self.opened_on:
            layout.prop(self, "replace", text=f"Replace {self.earlier}")

    def _mark(self, context) -> tuple:
        """(rig, body, garments, the mark, notes). Raises Refused; nothing is changed."""
        garments, notes = _garments(context)
        if not garments:
            raise Refused("Select the garments of the outfit" + (f" ({'; '.join(notes)})" if notes else ""))
        arm = PB.rig_for(context, self.armature, garments)
        if arm is None:
            raise Refused(f"{self.armature} is not a rig with an assembled body in this scene" if self.armature
                          else "Pick the character's rig: make it the active object, or set Rig")
        body, why = PB._lod0([arm], "body")
        if body is None:
            raise Refused(why or f"{arm.name} holds no LOD 0 body mesh")
        why = PB.write_refusal(body)
        if why:
            raise Refused(why)
        if not len(body.data.uv_layers):
            raise Refused(f"{body.name} has no UV map for the mask")
        if context.view_layer.objects.get(body.name) != body:
            raise Refused(f"{body.name} isn't in the view layer: include its collection (its checkbox in the Outliner)")
        for obj in garments:
            why = not_shown(context, obj) or _unfit(obj, arm)
            if why:
                raise Refused(why)
            bound = export_ue._binding(obj, arm, strict=True)
            left_out = [m.name for m in obj.modifiers if (m.show_viewport or m.show_render) and m not in bound
                        and (m.type != "ARMATURE" or m.object is not None)]
            if left_out:
                notes.append(f"{obj.name} was read without its modifiers {', '.join(left_out)}, as Export to Unreal "
                             "writes it")
            keys = obj.data.shape_keys
            shaped = [k.name for k in keys.key_blocks if k != keys.reference_key and k.value and not k.mute] \
                if keys else []
            if shaped:
                notes.append(f"{obj.name} was read with its shape keys {', '.join(shaped)} at 0, as Unreal shows it")
        kept = PB._Kept(context, [body], frame_change=False)
        try:
            kept.enable_skin(context)
            mark = find(context, arm, body, garments, self.depth, self.distance, self.margin)
        finally:
            kept.restore(context)
        return arm, body, garments, mark, notes

    def execute(self, context):
        try:
            arm, body, garments, mark, notes = self._mark(context)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        old = mark_of(body)
        offered = not self.opened_on or (self.opened_on == str(rig.owner_key(body)) and old is not None
                                         and old[0].name == self.earlier)
        kept = _write_mark(body, arm, garments, mark, self.replace and offered)
        if kept:
            notes.append(f"The vertex group {kept} stays, and is no longer the mark: delete it if you don't need it")
        names = ", ".join(o.name for o in garments)
        marked = int((mark > 0).sum())
        if marked:
            msg = (f"Marked {marked} of {len(mark)} vertices of {body.name} as covered by {names} (vertex group "
                   f"{mark_of(body)[0].name}): check it in Weight Paint, and in other poses")
        else:
            msg = f"{names} cover no skin of {body.name} within {self.distance:g} mm: it has no mark"
        self.report({"WARNING"} if notes or not marked else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


CLASSES = (MFB_OT_find_covered_skin,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Penetration Report (Character Assembler > Bind to Body): where the selected garments go under the character's skin.

The skin is the rig's LOD 0 body mesh and LOD 0 head mesh (the head from the same rig with Combine Skeletons, or
from the head rig that follows it), hidden or not. Both the garments and the skin are read as they show (the
depsgraph: the rig's pose, shape keys, modifiers), at the current frame or at each frame of a range. For each
garment vertex, core.penetration gives its signed distance to the nearest point of the skin's surface; vertices
whose nearest point lies on an open edge of the skin are counted apart (ambiguous), and so, optionally, are garment
faces that cross the skin with none of their vertices under it.

The result goes to the operator report and is stored on the armature (`mfb_penetration_report`). Optionally, each
garment gets a colour layer showing the depth at the worst frame; Export to Unreal leaves it out. Everything else
is given back: the current frame, every value the scene's animation writes (keyed or not, on any datablock), and
the skin meshes' Disable in Viewports (they are enabled for the time of the measurement).
"""
from __future__ import annotations

import re
from functools import cached_property

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..core import penetration as P
from . import bind, rig
from .assemble import PROP_SKIN
from .build import PROP_MESH_INDEX, PROP_ROLE

PROP_REPORT = "mfb_penetration_report"
FOLLOW_BODY = "mfb_follow_body"       # build.follow_bones: a split head rig's constraints on the body rig
PROP_COLLECTION_LOD = "mfb_lod"       # assemble: the LOD of the meshes in a collection

# Modifiers that move vertices and keep them as they are, in their order (and the faces): with only these on, a
# garment shows its own vertices at every frame, so they can be counted over frames and coloured.
DEFORM_ONLY = {"ARMATURE", "CAST", "CLOTH", "COLLISION", "CORRECTIVE_SMOOTH", "CURVE", "DISPLACE", "HOOK",
               "LAPLACIANDEFORM", "LAPLACIANSMOOTH", "LATTICE", "MESH_DEFORM", "NORMAL_EDIT", "SHRINKWRAP",
               "SIMPLE_DEFORM", "SMOOTH", "SOFT_BODY", "SURFACE_DEFORM", "UV_PROJECT", "UV_WARP",
               "VERTEX_WEIGHT_EDIT", "VERTEX_WEIGHT_MIX", "VERTEX_WEIGHT_PROXIMITY", "WARP", "WAVE",
               "WEIGHTED_NORMAL", "DATA_TRANSFER", "MESH_CACHE"}


class Refused(Exception):
    """Why the report can't be made; nothing is changed."""


def _selected_meshes(context) -> list:
    return [o for o in context.selected_objects if o.type == "MESH"]


def rig_for(context, name: str, garments):
    """The rig named `name`; else the active rig or the scene's only one (bind._pick_rig); else the rig the
    garments are bound to, if they share one."""
    arm = bind._pick_rig(context, name)
    if arm is not None or name:
        return arm
    rigs = bind.body_rigs(context.scene)
    owners = {o.parent for o in garments if o.parent in rigs}
    owners |= {m.object for o in garments for m in o.modifiers if m.type == "ARMATURE" and m.object in rigs}
    return next(iter(owners)) if len(owners) == 1 else None


def default_range(context, arm) -> tuple[int, int]:
    """The frame range a report starts on: the rig's action's, else the scene's."""
    action = arm.animation_data.action if arm is not None and arm.animation_data else None
    start, end = action.frame_range if action is not None else (context.scene.frame_start, context.scene.frame_end)
    return int(start), int(end)


# ---------------------------------------------------------------- the skin

def _head_rigs(context, arm) -> list:
    """`arm` and the split head rigs of the scene that follow it."""
    out = [arm]
    for o in context.scene.objects:
        if o.type == "ARMATURE" and o != arm and o.pose is not None and any(
                c.name.startswith(FOLLOW_BODY) and getattr(c, "target", None) == arm
                for pb in o.pose.bones for c in pb.constraints):
            out.append(o)
    return out


def mesh_lod(obj, role: str):
    """The LOD a character mesh was built for: its collection's (as the assembler records it), else its mesh's name
    (`<role>_lod<n>_mesh`), else None."""
    for c in obj.users_collection:
        if PROP_COLLECTION_LOD in c:
            return int(c[PROP_COLLECTION_LOD])
    m = re.fullmatch(rf"{role}_lod(\d+)_mesh", obj.data.name.split(".")[0])
    return int(m.group(1)) if m else None


def _lod0(owners, role: str) -> tuple:
    """(mesh, why) for the character's LOD 0 skin mesh of `role` among the owners' children: the one the assembler
    recorded on its armature (`mfb_skin`), selected or not; refused if it is no longer there at LOD 0 (never another
    mesh in its place). A rig assembled before that record: the only LOD 0 one (by its collection, else its mesh name; for the head, named `head_lod<n>_mesh`, not the
    eyes or teeth). Copies of it can't be told from it then, so several are refused."""
    found = [o for a in owners for o in a.children if o.type == "MESH" and o.get(PROP_ROLE) == role
             and PROP_MESH_INDEX in o and rig.PROP_PREVIEW_MESH not in o]
    for a in owners:
        record = a.get(PROP_SKIN)
        if record is None or not hasattr(record, "keys") or role not in record.keys():
            continue
        obj = record[role]
        if obj in found and mesh_lod(obj, role) in (0, None):
            return obj, ""
        what = (f"its LOD 0 {role} mesh {obj.name} is no longer on {a.name} at LOD 0" if obj is not None
                else f"its LOD 0 {role} mesh was deleted")
        return None, (f"The character's skin can't be found: {what}. Put it back on the rig (parent it to "
                      f"{a.name}, in its LOD 0 collection), or assemble the character again")
    if role == "head":
        found = [o for o in found if re.fullmatch(r"head_lod\d+_mesh", o.data.name.split(".")[0])]
    lods = {}
    for o in found:
        lod = mesh_lod(o, role)
        if lod is not None:
            lods.setdefault(lod, []).append(o)
    zero = lods.get(0, [])
    if len(zero) == 1:
        return zero[0], ""
    if zero:
        names = ", ".join(sorted(o.name for o in zero))
        return None, (f"{names} are all LOD 0 {role} meshes of the character, and this rig doesn't record which is "
                      "its own (assembled with an earlier version): delete the copies, or take them off the rig")
    if lods:
        return None, (f"The character has no LOD 0 {role} mesh (its most detailed is LOD {min(lods)}): assemble it "
                      "with LOD 0 to check against its skin")
    return None, ""


def skin_meshes(context, arm) -> list:
    """The LOD 0 body mesh and, if the character has one, its LOD 0 head mesh. Raises Refused."""
    body, why = _lod0([arm], "body")
    if body is None:
        raise Refused(why or f"{arm.name} holds no LOD 0 body mesh to check against")
    head, why = _lod0(_head_rigs(context, arm), "head")
    if why:
        raise Refused(why)
    return [body] + ([head] if head is not None else [])


def mm_per_unit(context) -> float:
    return (float(context.scene.unit_settings.scale_length) or 1.0) * 1000.0


# ---------------------------------------------------------------- what the report gives back

_ID_COLLECTIONS = ("objects", "meshes", "shape_keys", "armatures", "materials", "node_groups", "textures", "worlds",
                   "scenes", "cameras", "lights", "curves", "lattices", "metaballs", "particles", "speakers",
                   "hair_curves", "pointclouds", "volumes", "grease_pencils", "movieclips", "masks", "cache_files",
                   "linestyles")


def _animated_ids():
    """Every local datablock that can hold animation, with the node trees embedded in materials, worlds, lights,
    scenes, textures and line styles."""
    for name in _ID_COLLECTIONS:
        for id_data in getattr(bpy.data, name, ()):
            if id_data.library:
                continue
            yield id_data
            tree = getattr(id_data, "node_tree", None)
            if tree is not None and name != "node_groups":
                yield tree


def _fcurves(action, slot):
    """The F-curves that animate the slot of `action` assigned to an ID (or an NLA strip). Blender 4.4 and later
    have slotted actions: there `action.fcurves`, while it exists (up to 4.5), is the first slot's only, so the
    assigned slot's channel bag is read whenever the action has slots."""
    if hasattr(action, "slots"):
        try:
            from bpy_extras.anim_utils import action_get_channelbag_for_slot
            bag = action_get_channelbag_for_slot(action, slot)
        except (ImportError, RuntimeError, TypeError):
            bag = None
        if bag is not None:
            return list(bag.fcurves)
        if slot is not None or len(action.slots):
            return []
    return list(action.fcurves) if hasattr(action, "fcurves") else []    # before 4.4: no slots


def _strips(strips):
    """NLA strips, the strips inside meta strips too."""
    for st in strips:
        yield st
        if st.type == "META":
            yield from _strips(st.strips)


def split_path(path: str):
    """(owner path, kind, key) of an RNA data path: 'location' -> ('', 'attr', 'location');
    'pose.bones["a.b"]["fit[mm]"]' -> ('pose.bones["a.b"]', 'item', 'fit[mm]'); 'x[2]' -> ('', 'item', 2).
    Dots and brackets inside quoted names don't split."""
    last_dot, last_open, quote, i = -1, -1, None, 0
    while i < len(path):
        ch = path[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == ".":
            last_dot = i
        elif ch == "[":
            last_open = i
        i += 1
    if path.endswith("]") and last_open > last_dot:
        key = path[last_open + 1:-1]
        if key[:1] in "\"'":
            key = bpy.utils.unescape_identifier(key[1:-1])
        else:
            key = int(key)
        return path[:last_open], "item", key
    if last_dot >= 0:
        return path[:last_dot], "attr", path[last_dot + 1:]
    return "", "attr", path


def _owner(id_data, base):
    return id_data.path_resolve(base) if base else id_data


def _element(v, index):
    """(what holds it, its key there) of element `index` of an array value, as an F-curve counts it: a matrix's
    elements column by column."""
    if isinstance(v, Matrix):
        return v[index % len(v)], index // len(v)
    return v, index


def _value(owner, kind, key, index):
    v = owner[key] if kind == "item" else getattr(owner, key)
    if hasattr(v, "__len__") and not isinstance(v, str):
        holder, i = _element(v, index)
        return holder[i], True
    return v, False


def animated_values() -> list:
    """Every value the animation of the file's datablocks writes now: [(id, path, index, value)]."""
    out, seen = [], set()
    for id_data in _animated_ids():
        ad = getattr(id_data, "animation_data", None)
        if ad is None:
            continue
        actions = [(ad.action, getattr(ad, "action_slot", None))] if ad.action else []
        actions += [(st.action, getattr(st, "action_slot", None)) for t in ad.nla_tracks for st in _strips(t.strips)
                    if st.action]
        for action, slot in actions:
            for fc in _fcurves(action, slot):
                key = (id_data.as_pointer(), fc.data_path, fc.array_index)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    base, kind, k = split_path(fc.data_path)
                    value, _ = _value(_owner(id_data, base), kind, k, fc.array_index)
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    continue
                out.append((id_data, fc.data_path, fc.array_index, value))
    return out


def write_back(values) -> None:
    for id_data, path, index, value in values:
        try:
            base, kind, k = split_path(path)
            owner = _owner(id_data, base)
            now, is_array = _value(owner, kind, k, index)
            if now == value:
                continue
            if is_array:
                holder, i = _element(owner[k] if kind == "item" else getattr(owner, k), index)
                holder[i] = value
            elif kind == "item":
                owner[k] = value
            else:
                setattr(owner, k, value)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, ReferenceError):
            continue


def _plain(value):
    """A custom property value as plain Python (groups as dicts, arrays as lists), to compare and to set back."""
    for how in ("to_dict", "to_list"):
        if hasattr(value, how):
            return getattr(value, how)()
    return value


def _props(holder) -> dict:
    """Every custom property of an object or bone as it is now; restoring it also deletes those added since
    (the live rig adds wrinkle values, and its wrinkle map record, the first time it runs)."""
    return {k: _plain(holder[k]) for k in holder.keys()}


def scene_state(context) -> list:
    """What handlers write on a frame change besides animation (the live rig: its bones, every shape key value of
    the head meshes, the wrinkle values on objects and the armature's record of them), as it is now: the pose of
    every local armature (with the bones' custom properties), every shape key value, and every local object's custom
    properties, with which there are. Not only the scene's: the live rig updates every rig in the file, and an
    animated face board linked into this scene drives a character that may be in another one."""
    out = []
    for o in bpy.data.objects:
        if not o.library:
            out.append((o, None, _props(o)))
        if o.type == "ARMATURE" and o.pose is not None and not o.library:
            for b in o.pose.bones:
                out.append((b, (b.location.copy(), b.rotation_quaternion.copy(), b.rotation_euler.copy(),
                                tuple(b.rotation_axis_angle), b.scale.copy()), _props(b)))
    for key in bpy.data.shape_keys:
        if not key.library:
            values = np.zeros(len(key.key_blocks), np.float32)
            key.key_blocks.foreach_get("value", values)
            out.append((key, values, None))
    return out


def put_back(state) -> None:
    for holder, channels, props in state:
        try:
            if isinstance(holder, bpy.types.Key):
                now = np.zeros(len(holder.key_blocks), np.float32)
                holder.key_blocks.foreach_get("value", now)
                if len(now) == len(channels) and not np.array_equal(now, channels):
                    holder.key_blocks.foreach_set("value", channels)
                    holder.user.update_tag()
                continue
            if channels is not None:
                loc, quat, euler, axis, scale = channels
                if holder.location != loc:
                    holder.location = loc
                if holder.rotation_quaternion != quat:
                    holder.rotation_quaternion = quat
                if holder.rotation_euler != euler:
                    holder.rotation_euler = euler
                if tuple(holder.rotation_axis_angle) != axis:
                    holder.rotation_axis_angle = axis
                if holder.scale != scale:
                    holder.scale = scale
            for k in [k for k in holder.keys() if k not in props]:
                del holder[k]
            for k, v in props.items():
                if k not in holder or _plain(holder[k]) != v:
                    holder[k] = v
        except (ReferenceError, AttributeError, TypeError, ValueError):
            continue


class _Kept:
    """What the report gives back: the frame, the values animation writes, what handlers write on a frame change,
    the skin meshes' Disable in Viewports."""

    def __init__(self, context, skins, frame_change: bool):
        self.scene = context.scene
        self.skins = skins
        self.frame = (self.scene.frame_current, self.scene.frame_subframe)
        self.disabled = [o for o in skins if o.hide_viewport]
        self.values = animated_values() if frame_change else []
        self.state = scene_state(context) if frame_change else []

    def enable_skin(self, context) -> None:
        """Enable the skin meshes in the viewport (they aren't evaluated otherwise); again after each frame change,
        which can disable them by a key."""
        off = [o for o in self.skins if o.hide_viewport]
        for o in off:
            o.hide_viewport = False
        if off:
            context.view_layer.update()

    def restore(self, context) -> None:
        """Set the frame back and the animated values, let the handlers run on them (the live rig writes its outputs
        for those inputs), then put back what was there before: the handlers then find their inputs unchanged."""
        if (self.scene.frame_current, self.scene.frame_subframe) != self.frame:
            self.scene.frame_set(self.frame[0], subframe=self.frame[1])
        write_back(self.values)
        for o in self.disabled:
            o.hide_viewport = True
        context.view_layer.update()
        if self.state:
            put_back(self.state)
            context.view_layer.update()


# ---------------------------------------------------------------- measuring

def evaluated(context, obj):
    """An object as it shows: (world points (V, 3), triangles (T, 3) wound outward in world space, each triangle's
    polygon (T,)). A mirroring transform (negative determinant) turns the winding inside out: it is reversed."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        m = np.array(ev.matrix_world, np.float64)
        co = np.zeros(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        if np.linalg.det(m[:3, :3]) < 0:
            tris = tris[:, ::-1].copy()
        polys = np.zeros(len(me.loop_triangles), np.int64)
        me.loop_triangles.foreach_get("polygon_index", polys)
        return co, tris, polys
    finally:
        ev.to_mesh_clear()


def keeps_vertices(obj, shown: int) -> bool:
    """Whether a garment shows its own vertices, in their order: as many as its mesh, through deformers only."""
    return shown == len(obj.data.vertices) and all(m.type in DEFORM_ONLY for m in obj.modifiers if m.show_viewport)


class SkinSurface:
    """The skin meshes as they show now. Their points are read at once; core's Skin (welded at the seam) and the BVH
    tree of its triangles are made when first used, and again after `forget`."""

    def __init__(self, context, skins, frame=None):
        points, tris, groups, base = [], [], [], 0
        for g, o in enumerate(skins):
            co, t, _ = evaluated(context, o)
            points.append(co)
            tris.append(t + base)
            groups.append(np.full(len(co), g))
            base += len(co)
        self.points, self.tris, self.groups = np.concatenate(points), np.concatenate(tris), np.concatenate(groups)
        if not len(self.tris):
            raise Refused(f"{', '.join(o.name for o in skins)} show no faces"
                          + (f" at frame {frame}" if frame is not None else "") + ": nothing to check against")
        self.mm = mm_per_unit(context)

    @cached_property
    def skin(self):
        return P.Skin(self.points, self.tris, self.groups, P.WELD_MM / self.mm)

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.points.tolist(), self.tris.tolist(), all_triangles=True)

    def forget(self) -> None:
        """Let go of what is made from the points (some 30 MB for a MetaHuman)."""
        self.__dict__.pop("skin", None)
        self.__dict__.pop("tree", None)

    def same(self, other) -> bool:
        """Whether another reading of the skin shows exactly the same points and triangles."""
        return np.array_equal(self.points, other.points) and np.array_equal(self.tris, other.tris)

    def signed(self, points, normals: bool = False):
        """(signed_mm, ambiguous) of world points; with `normals`, also the unit pseudo-normal at each one's nearest
        skin point (core.penetration.Skin.classify)."""
        n = len(points)
        nearest, index = np.zeros((n, 3)), np.zeros(n, np.int64)
        for i, p in enumerate(points):
            loc, _, idx, _ = self.tree.find_nearest(Vector(p))
            nearest[i], index[i] = loc, idx
        return self.skin.classify(points, nearest, index, self.mm, normals=normals)


def measure(context, kept, skins, garments, frames, crossing: bool, seen=None, skin=None):
    """Measure the garments against the skin at each frame of `frames` (None: as the scene shows now, without
    setting the frame). The caller gives the frame back (`kept`). Returns (tally, {name: (signed_mm, ambiguous)} at
    the worst frame, the first if nothing is under the skin, {name: whether it showed its own vertices at every
    frame measured}). Raises Refused, also when over a range a garment doesn't show its own vertices: a vertex
    number must mean one vertex throughout. `seen(obj, frame index, world points, signed_mm, ambiguous)`, if given,
    is called with each garment at each frame; `skin(frame index)`, if given, says the SkinSurface to measure against
    at a frame, once the scene is there."""
    tally = P.Tally()
    at_worst, own = None, {o.name: True for o in garments}
    for fi, f in enumerate(frames or [None]):
        if f is not None:
            context.scene.frame_set(f)
            kept.enable_skin(context)
        surface = SkinSurface(context, skins, f) if skin is None else skin(fi)
        here = {}
        for obj in garments:
            co, tris, polys = evaluated(context, obj)
            if not keeps_vertices(obj, len(co)):
                own[obj.name] = False
                if frames is not None and len(frames) > 1:
                    raise Refused(f"{obj.name}'s modifiers may change or reorder its vertices from frame to frame: "
                                  "turn off those that aren't deformers in the viewport, or check one frame at a "
                                  "time")
            signed, amb = surface.signed(co)
            hits = ()
            if crossing and len(tris):
                tree = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
                clean = ~(P.under(signed, amb) | amb)
                hits = P.crossing_polygons(tris, polys, clean, [g for _, g in surface.tree.overlap(tree)])
            tally.add(obj.name, f, signed, amb, co, hits)
            here[obj.name] = (signed, amb)
            if seen is not None:
                seen(obj, fi, co, signed, amb)
        if at_worst is None or tally.worst["frame"] == f and tally.worst["depth"] > 0.0:
            at_worst = here
    return tally, at_worst, own


def summary(arm, skins, garments, frames, kept, tally, crossing: bool) -> dict:
    """The report stored on the armature (PROP_REPORT), from a measurement."""
    now = kept.frame[0] + kept.frame[1]
    worst = tally.worst
    totals = tally.totals()
    report = {"rig": arm.name, "skin": ", ".join(o.name for o in skins),
              "garments": ", ".join(o.name for o in garments),
              "frames": f"{frames[0]}-{frames[-1]}" if frames else f"{now:g}",
              "vertices": totals["vertices"], "under": totals["under"], "ambiguous": totals["ambiguous"],
              "max_depth_mm": worst["depth"]}
    if worst["vertex"] >= 0:                     # the deepest vertex under the skin; none if none goes under
        report.update({"worst_mesh": worst["mesh"], "worst_vertex": worst["vertex"],
                       "worst_frame": worst["frame"] if worst["frame"] is not None else now,
                       "worst_location": worst["location"]})
    if crossing:
        report["crossing_faces"] = totals["crossing_faces"]
    return report


# ---------------------------------------------------------------- colours

def _object_users(me) -> int:
    return sum(1 for o in bpy.data.objects if o.data == me)


def write_refusal(obj) -> str:
    """Why nothing can be written on a garment's mesh (empty if it can)."""
    if obj.data.library or obj.library:
        return f"{obj.name} is linked from another file"
    if _object_users(obj.data) > 1:
        return f"{obj.name} shares its mesh with other objects, which sit elsewhere"
    return ""


def _paint(obj, signed, ambiguous, full_mm) -> None:
    me = obj.data
    _unpaint(obj)
    attr = me.color_attributes.new(P.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    attr.data.foreach_set("color", P.ramp(signed, ambiguous, full_mm).ravel())
    me[P.PROP_COLOURS], me[P.PROP_RED] = attr.name, float(full_mm)
    me.color_attributes.active_color = attr
    me.update()


def _unpaint(obj) -> None:
    me = obj.data
    if me.get(P.PROP_COLOURS) is None:
        return
    attr = P.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    for key in (P.PROP_COLOURS, P.PROP_RED):
        me.pop(key, None)
    me.update()


# ---------------------------------------------------------------- the operator

def _rig_changed(self, context):
    arm = context.scene.objects.get(self.armature)
    if arm is not None and arm.type == "ARMATURE":
        self.frame_start, self.frame_end = default_range(context, arm)


class MFB_OT_penetration_report(bpy.types.Operator):
    """Find where the selected garments go under the character's skin (its LOD 0 body and head meshes, hidden or
    not), at the current frame or over a frame range: the vertices under it, the deepest one and its frame"""
    bl_idname = "mfb.penetration_report"
    bl_label = "Penetration Report"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body). "
                             "Choosing it sets the frame range to its action's", options={"SKIP_SAVE"},
                             update=_rig_changed)
    use_range: BoolProperty(name="Frame Range", default=False,
                            description="Check each frame of a range (the rig's action's, by default) instead of "
                                        "the current frame only")
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=1)
    frame_step: IntProperty(name="Step", default=1, min=1)
    crossing: BoolProperty(name="Count Crossing Faces", default=True,
                           description="Also count garment faces that cut through the skin with none of their "
                                       "vertices under it")
    colours: BoolProperty(name="Colour the Garments", default=True,
                          description="Show the depth at the worst frame on each garment, in an MFB Penetration "
                                      "colour attribute (Viewport Shading > Color > Attribute)")
    full_mm: FloatProperty(name="Red At (mm)", default=P.RED_MM, min=0.1, soft_max=50.0,
                           description="The depth shown in red; yellow is just under the skin")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = rig_for(context, self.armature, _selected_meshes(context))
        self.armature = arm.name if arm else ""                 # sets the range (_rig_changed)
        self.frame_start, self.frame_end = default_range(context, arm)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "use_range")
        col = layout.column(align=True)
        col.active = self.use_range
        col.prop(self, "frame_start")
        col.prop(self, "frame_end")
        col.prop(self, "frame_step")
        layout.prop(self, "crossing")
        layout.prop(self, "colours")
        row = layout.row()
        row.active = self.colours
        row.prop(self, "full_mm")

    def execute(self, context):
        selected = [o for o in _selected_meshes(context) if len(o.data.vertices)]
        if not selected:
            self.report({"ERROR"}, "Select the garments to check")
            return {"CANCELLED"}
        arm = rig_for(context, self.armature, selected)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a rig with an assembled body in this scene"
                        if self.armature else "Pick the character's rig: make it the active object, or set Rig")
            return {"CANCELLED"}
        if self.use_range and self.frame_end < self.frame_start:
            self.report({"ERROR"}, f"End frame {self.frame_end} is before Start frame {self.frame_start}")
            return {"CANCELLED"}
        try:
            skins = skin_meshes(context, arm)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        garments = [o for o in selected if o not in skins]
        notes = [f"{o.name} is the character's skin, not a garment" for o in selected if o in skins]
        if not garments:
            self.report({"ERROR"}, "Select the garments to check: " + "; ".join(notes))
            return {"CANCELLED"}
        out = [o.name for o in skins + garments if context.view_layer.objects.get(o.name) != o]
        if out:
            self.report({"ERROR"}, f"{', '.join(out)} isn't in the view layer: include its collection (its "
                                   "checkbox in the Outliner)")
            return {"CANCELLED"}
        frames = list(range(self.frame_start, self.frame_end + 1, self.frame_step)) if self.use_range else None
        kept = _Kept(context, skins, frame_change=frames is not None)
        try:
            kept.enable_skin(context)
            tally, at_worst, own = measure(context, kept, skins, garments, frames, self.crossing)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            kept.restore(context)

        report = summary(arm, skins, garments, frames, kept, tally, self.crossing)
        span, worst, totals = report["frames"], tally.worst, tally.totals()
        arm[PROP_REPORT] = report

        if len(skins) == 1:
            notes.append(f"{arm.name} has no head mesh: only the body is checked")
        for obj in garments:
            why = write_refusal(obj)
            if why:
                if self.colours or obj.data.get(P.PROP_COLOURS) is not None:
                    notes.append(f"{why}: its colours aren't changed")
            elif self.colours and own[obj.name]:
                _paint(obj, *at_worst[obj.name], self.full_mm)
            else:
                _unpaint(obj)
                if self.colours:
                    notes.append(f"{obj.name}'s modifiers change its vertices (vertex numbers are those of the mesh "
                                 "as it shows): not coloured")
        if totals["under"]:
            msg = (f"{totals['under']} of {totals['vertices']} garment vertices go under the skin (frame {span}); "
                   f"deepest {worst['depth']:.2f} mm, {worst['mesh']} vertex {worst['vertex']} at frame "
                   f"{report['worst_frame']}")
        else:
            msg = f"No garment vertex goes under the skin ({totals['vertices']} vertices, frame {span})"
        msg += f"; skin: {report['skin']}"
        if totals["ambiguous"]:
            notes.append(f"{totals['ambiguous']} vertices are nearest an open edge of the skin, where its side "
                         "can't be told")
        if self.crossing and totals["crossing_faces"]:
            notes.append(f"{totals['crossing_faces']} garment faces cross the skin with no vertex under it")
        self.report({"WARNING"} if totals["under"] or notes else {"INFO"},
                    msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


CLASSES = (MFB_OT_penetration_report,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Eyelash Maker (Groom Exporter panel): strand eyelashes along the lid edges of an assembled MetaHuman head.

Make Eyelashes reads the head's LOD 0 mesh at rest, finds its four lid edges (core.wrap.Head) and its eyeballs, and
grows the lashes there (core.eyelash). They go into one hair Curves object, `<rig>_Eyelashes`, parented to the head and
attached to it: its surface is the head with the assembler's UV map, each lash has its root's UV
(`surface_uv_coordinate`), the head keeps its Rest Position, and a geometry nodes modifier with Blender's Deform Curves
on Surface node moves each lash with the skin it grows from. So the lashes close with the blink, whether the face rig
moves the lids by joints or by blend shapes. Made again, the lashes take the place of the last ones in the same object.

The head's own lash mesh (eyelashes_lod<n>_mesh) is hidden while strand lashes are there, and shown again by Remove
Eyelashes. The lashes go into the Groom Exporter's list as their own group, "Eyelashes".
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Matrix

from ..blender import meshio as MIO
from ..blender import rig
from ..core import eyelash as E
from ..core import wrap as W
from . import ui as gui
from .attach import PROP_REST_BY, need_rest, release_rest

# On the lashes object: {"rig", "head", "hidden": [{"name", "hidden", "render"}]}, and "rest" (it turned the head's
# Rest Position on) in files from before the head remembered that itself.
PROP = "mfb_eyelashes"
NOT_IN_LAYER = -1                   # a lash mesh's "hidden" while the view layer doesn't hold it: not known
GROUP_NAME = "Eyelashes"
NODE_GROUP = MOD_NAME = "MfB Eyelashes Follow"
PROP_GROUP = "mfb_eyelashes_follow"     # on the node group: its version
DEFORM_NODE = "GeometryNodeDeformCurvesOnSurface"
UV_MAP = "UVMap"                # the Character Assembler's UV map
UV_ATTR = "surface_uv_coordinate"
MATERIAL = "MfB Eyelashes"


class Refused(Exception):
    """Why the lashes can't be made; nothing is changed."""


# --------------------------------------------------------------------------- settings


def _apply_style(self, _context):
    st = E.STYLES[self.style]
    for lid, values in (("upper", st.upper), ("lower", st.lower)):
        setattr(self, f"{lid}_count", values.count)
        setattr(self, f"{lid}_length", values.length)
        setattr(self, f"{lid}_curl", values.curl)
    for k in ("spread", "inner", "outer", "peak", "random"):
        setattr(self, k, getattr(st, k))


_N = E.STYLES["NATURAL"]


class MFB_EyelashSettings(bpy.types.PropertyGroup):
    style: EnumProperty(
        name="Style", update=_apply_style, default="NATURAL",
        items=(("NATURAL", "Natural", "Medium lashes, a full lower row"),
               ("LONG", "Long", "Longer, denser and more curled lashes, longest at the outer corner"),
               ("SPARSE_LOWER", "Sparse Lower", "Natural upper lashes, few short lower ones")),
        description="Sets the counts, lengths, curls and the curve below. Change any of them after")
    upper_count: IntProperty(name="Count", default=_N.upper.count, min=0, max=400,
                             description="Upper lashes per eye")
    upper_length: FloatProperty(name="Length (mm)", default=_N.upper.length, min=0.5, max=30.0,
                                description="Length of the longest upper lashes, at the peak of the curve")
    upper_curl: FloatProperty(name="Curl (°)", default=_N.upper.curl, min=0.0, max=120.0,
                              description="How far an upper lash turns up from root to tip, at the peak")
    lower_count: IntProperty(name="Count", default=_N.lower.count, min=0, max=400,
                             description="Lower lashes per eye")
    lower_length: FloatProperty(name="Length (mm)", default=_N.lower.length, min=0.5, max=30.0,
                                description="Length of the longest lower lashes, at the peak of the curve")
    lower_curl: FloatProperty(name="Curl (°)", default=_N.lower.curl, min=0.0, max=120.0,
                              description="How far a lower lash turns down from root to tip, at the peak")
    spread: FloatProperty(name="Spread", default=_N.spread, min=0.0, max=1.0, subtype="FACTOR",
                          description="How far the lashes fan out toward the corners: 0 all straight out")
    inner: FloatProperty(name="Inner Corner", default=_N.inner, min=0.05, max=1.5, subtype="FACTOR",
                         description="Length, curl and density at the inner corner, as a share of the peak's")
    outer: FloatProperty(name="Outer Corner", default=_N.outer, min=0.05, max=1.5, subtype="FACTOR",
                         description="Length, curl and density at the outer corner, as a share of the peak's")
    peak: FloatProperty(name="Peak", default=_N.peak, min=0.05, max=0.95, subtype="FACTOR",
                        description="Where the lashes are longest, densest and most curled: 0 at the inner "
                                    "corner, 1 at the outer one")
    random: FloatProperty(name="Random", default=_N.random, min=0.0, max=1.0, subtype="FACTOR",
                          description="How much length, angle and spacing vary from lash to lash")
    seed: IntProperty(name="Seed", default=0, min=0, description="Another seed gives other random variations")
    width: FloatProperty(name="Width (mm)", default=0.08, min=0.005, max=0.5,
                         description="Width of a lash at its root. It thins to a quarter of that at the tip")
    hide_mesh: BoolProperty(name="Hide Lash Mesh", default=True,
                            description="Hide the head's own lash mesh (eyelashes_lod<n>_mesh) while the strand "
                                        "lashes are there. Remove Eyelashes shows it again")


def settings_of(s: MFB_EyelashSettings) -> E.Settings:
    st = E.STYLES[s.style]
    return E.Settings(upper=E.LidLashes(s.upper_count, s.upper_length, s.upper_curl, st.upper.lift),
                      lower=E.LidLashes(s.lower_count, s.lower_length, s.lower_curl, st.lower.lift),
                      spread=s.spread, inner=s.inner, outer=s.outer, peak=s.peak, random=s.random, seed=s.seed,
                      width=s.width)


# --------------------------------------------------------------------------- the character


def head_of(arm):
    """The armature's assembled LOD 0 head mesh, or None. Raises Refused when it has several (a duplicate)."""
    heads = [o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == "head_lod0_mesh"
             and "mfb_mesh_index" in o and rig.PROP_PREVIEW_MESH not in o]
    if len(heads) > 1:
        raise Refused(f"{arm.name} has {len(heads)} LOD 0 head meshes ({', '.join(o.name for o in heads)}): delete "
                      f"the copies, or unparent them from the rig")
    return heads[0] if heads else None


def _has_head(obj) -> bool:
    if obj is None or obj.type != "ARMATURE":
        return False
    try:
        return head_of(obj) is not None
    except Refused:
        return True                                    # a character still: make() says what's wrong


def lashes_of(arm, but=None):
    """The lashes object (not `but`) Make Eyelashes made for the rig `arm` (by its name, or its head when the rig was
    renamed), or None."""
    return next((o for o in bpy.data.objects if o.type == "CURVES" and PROP in o and o != but
                 and (o[PROP].get("rig") == arm.name or (o.parent is not None and o.parent.parent == arm))), None)


def pick_character(context):
    """The rig to make lashes for: the one selected (its rig, one of its meshes or its lashes), else the scene's
    only character. Raises Refused."""
    obj = context.active_object
    if obj is not None:
        if obj.type == "CURVES" and PROP in obj:
            obj = context.scene.objects.get(obj[PROP].get("rig", ""))
        elif obj.type != "ARMATURE":
            obj = obj.parent
        if _has_head(obj):
            return obj
    rigs = [o for o in context.scene.objects if _has_head(o)]
    if len(rigs) == 1:
        return rigs[0]
    raise Refused("Select the character (its rig or its head) first" if rigs else
                  "No assembled MetaHuman head in this scene: assemble one with the Character Assembler first")


def unsupported() -> str:
    """Why this Blender can't attach lashes to the head, or ""."""
    if not hasattr(bpy.types, DEFORM_NODE) or "add_rest_position_attribute" not in bpy.types.Object.bl_rna.properties:
        return "Eyelash Maker needs Blender's Deform Curves on Surface node and Rest Position (Blender 3.5 or later)"
    return ""


class _MeshLayout:
    """A Blender mesh as core.wrap.Head reads a DNA mesh: each face corner is a layout with its vertex and its UV."""

    def __init__(self, me, uv_layer):
        corners = MIO.read(me.loops, "vertex_index", 1, np.int64)
        starts = MIO.read(me.polygons, "loop_start", 1, np.int64).tolist()
        sizes = MIO.read(me.polygons, "loop_total", 1, np.int64).tolist()
        self.positions = MIO.positions(me, np.float64)
        self.faces = [list(range(s, s + n)) for s, n in zip(starts, sizes)]
        self.layout_positions = corners
        self.uvs = MIO.read(uv_layer.data, "uv", 2, np.float64)
        self.layout_uvs = np.arange(len(corners))


def _to_local(obj, points, target) -> np.ndarray:
    """`obj`'s local points in `target`'s local space."""
    m = np.array(target.matrix_world.inverted() @ obj.matrix_world, np.float64)
    return np.asarray(points, np.float64) @ m[:3, :3].T + m[:3, 3]


def _eyes(arm, head) -> list[tuple[np.ndarray, float]]:
    """The eyeballs (centre, radius) of the character, in the head's space: the most detailed LOD built of each."""
    out = []
    for part in ("eyeLeft", "eyeRight"):
        meshes = sorted((o for o in arm.children if o.type == "MESH" and o.data.name.startswith(part + "_lod")
                         and rig.PROP_PREVIEW_MESH not in o and len(o.data.vertices)),
                        key=lambda o: o.data.name)
        if meshes:
            out.append(E.eyeball(_to_local(meshes[0], MIO.positions(meshes[0].data, np.float64), head)))
    return out


def _unit(arm, head) -> float:
    """The head's own units per millimetre."""
    world = 0.001 if rig.assembled_in_metres(arm) else 0.1
    scale = float(np.cbrt(abs(np.linalg.det(np.array(head.matrix_world.to_3x3()))))) or 1.0
    return world / scale


def read_lids(arm, head) -> list[E.Lid]:
    """The four lid edges of the head, at rest, in its own space. Raises Refused."""
    if head.mode == "EDIT" or head.data.is_editmode:
        raise Refused(f"{head.name} is in Edit Mode: switch to Object Mode first")
    uv = head.data.uv_layers.get(UV_MAP)
    if uv is None:
        raise Refused(f"{head.name} has no {UV_MAP} UV map: the lid edges are found by their UVs. Assemble the head "
                      f"again")
    try:
        parts = W.Head(_MeshLayout(head.data, uv))
    except W.NotAHead as exc:
        raise Refused(f"{head.name} doesn't have the MetaHuman head's LOD 0 topology ({exc}): its lid edges can't be "
                      f"found") from None
    eyes = _eyes(arm, head)
    if len(eyes) < 2:
        raise Refused(f"{arm.name} has no eyeballs (eyeLeft_lod0_mesh and eyeRight_lod0_mesh): the lashes grow out "
                      f"from them. Assemble the head with its eyes")
    points = MIO.positions(head.data, np.float64)
    by_side = {s: eyes[E.which_eye(points[parts.loops[f"lid_{s}"]], eyes)] for s in E.SIDES}
    return E.lids_from_head(parts, points, by_side)


# --------------------------------------------------------------------------- the lashes object


def node_group():
    """The node group of the lashes' modifier: Deform Curves on Surface."""
    tree = next((g for g in bpy.data.node_groups if g.get(PROP_GROUP) == 1 and g.library is None), None)
    if tree is not None:
        return tree
    tree = bpy.data.node_groups.new(NODE_GROUP, "GeometryNodeTree")
    tree[PROP_GROUP] = 1
    tree.interface.new_socket("Curves", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Curves", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, deform, gout = (tree.nodes.new(t) for t in ("NodeGroupInput", DEFORM_NODE, "NodeGroupOutput"))
    for i, n in enumerate((gin, deform, gout)):
        n.location = (220.0 * i, 0.0)
    tree.links.new(gin.outputs[0], deform.inputs[0])
    tree.links.new(deform.outputs[0], gout.inputs[0])
    return tree


def _material():
    mat = bpy.data.materials.get(MATERIAL)
    if mat is None:
        mat = bpy.data.materials.new(MATERIAL)
        mat.diffuse_color = (0.02, 0.015, 0.012, 1.0)
        mat.roughness = 0.5
        if hasattr(mat, "use_nodes"):
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.02, 0.015, 0.012, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.5
    return mat


def _curves_data(name: str, lashes: E.Lashes, head):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves(lashes.sizes.tolist())
    MIO.write(cd.position_data, "vector", lashes.points)
    radius = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    MIO.write(radius.data, "value", lashes.radius)
    uv = cd.attributes.new(UV_ATTR, "FLOAT2", "CURVE")
    MIO.write(uv.data, "vector", lashes.uvs)
    cd.surface = head
    cd.surface_uv_map = UV_MAP
    cd.materials.append(_material())
    return cd


def _hide_lash_meshes(arm, obj, hide: bool) -> int:
    """Hide the head's own lash meshes (remembering how they were on the lashes object), or show them as they were.
    A lash mesh the view layer doesn't hold (its LOD's collection is unticked in the Outliner) can't be hidden or
    shown there, and Blender raises an error when asked: it is only kept out of renders, and given back to them.
    Returns how many changed."""
    layer = bpy.context.view_layer
    state = obj[PROP].to_dict()
    held = {h["name"]: h for h in state.get("hidden", [])}
    n = 0
    if hide:
        meshes = [o for o in arm.children if o.type == "MESH" and o.data.name.startswith("eyelashes_lod")]
        for m in meshes:
            h = held.setdefault(m.name, {"name": m.name, "hidden": NOT_IN_LAYER, "render": int(m.hide_render)})
            if h["hidden"] == NOT_IN_LAYER and layer.objects.get(m.name) == m:
                h["hidden"] = int(m.hide_get())
        state["hidden"] = list(held.values())
        obj[PROP] = state                   # kept before a mesh is hidden: Remove shows again whatever was hidden
        for m in meshes:
            there = layer.objects.get(m.name) == m
            if not ((not there or m.hide_get()) and m.hide_render):
                if there:
                    m.hide_set(True)
                m.hide_render = True
                n += 1
        return n
    for h in held.values():
        m = bpy.data.objects.get(h["name"])
        if m is not None:
            if h["hidden"] != NOT_IN_LAYER and layer.objects.get(m.name) == m:
                m.hide_set(bool(h["hidden"]))
            m.hide_render = bool(h["render"])
            n += 1
    state["hidden"] = []
    obj[PROP] = state
    return n


def make(context, arm, s: E.Settings, hide_mesh: bool = True):
    """Make (or make again) the eyelashes of the rig `arm`. Returns (the lashes object, notes). Raises Refused before
    changing anything."""
    why = unsupported()
    if why:
        raise Refused(why)
    head = head_of(arm)
    if head is None:
        raise Refused(f"{arm.name} has no assembled LOD 0 head mesh (head_lod0_mesh)")
    lids = read_lids(arm, head)
    lashes = E.make(lids, s, _unit(arm, head))
    if not lashes.count:
        raise Refused("Count is 0 on both lids: set how many lashes to make")
    old = lashes_of(arm)
    if old is not None and (old.library or old.mode != "OBJECT"):
        raise Refused(f"{old.name} is {'linked from another file' if old.library else 'being edited'}: "
                      f"{'make it local' if old.library else 'switch to Object Mode'} first")
    notes = []
    gap = E.clearance(lashes, lids)
    if (gap < 0).any():
        notes.append(f"{int((gap < 0).sum())} lashes go into the eyeball: lower Curl or Spread, or shorten them")

    name = f"{arm.name}_Eyelashes"
    cd = _curves_data(name, lashes, head)
    if old is None:
        obj = bpy.data.objects.new(name, cd)
        for coll in head.users_collection or (context.scene.collection,):
            coll.objects.link(obj)
        obj[PROP] = {"rig": arm.name, "head": head.name, "hidden": []}
    else:
        obj, was = old, old.data
        obj.data = cd
        if not obj.users_collection:                    # unlinked from the scene, not yet purged
            for coll in head.users_collection or (context.scene.collection,):
                coll.objects.link(obj)
        for mat in was.materials:                       # keep a material the user gave the lashes
            if mat is not None and mat.name != MATERIAL:
                cd.materials.clear()
                cd.materials.append(mat)
                break
        if was.users == 0:
            bpy.data.hair_curves.remove(was)
        state = obj[PROP].to_dict()
        state["rig"], state["head"] = arm.name, head.name
        obj[PROP] = state
    obj.parent = head
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = Matrix()
    obj.matrix_basis = Matrix()
    need_rest(head)
    mod = next((m for m in obj.modifiers if m.type == "NODES" and m.node_group is not None
                and PROP_GROUP in m.node_group), None) or obj.modifiers.new(MOD_NAME, "NODES")
    mod.node_group = node_group()
    _hide_lash_meshes(arm, obj, hide_mesh)
    _add_to_exporter(context, obj)
    obj.update_tag()
    return obj, notes


def _add_to_exporter(context, obj) -> None:
    """List the lashes in the Groom Exporter as their own group, "Eyelashes", once: settings made there stay."""
    gs = context.scene.mfb_groom
    listed = {it.obj.name for it in gs.items if it.obj}
    gui.refresh(context)
    if obj.name in listed:
        return
    item = next((it for it in gs.items if it.obj == obj), None)
    if item is None:
        return
    others = [it.group_id for it in gs.items if it.obj != obj]
    item.group_id = max(others) + 1 if others else 0
    item.group_name = GROUP_NAME
    item.guides = False


def moved(lashes, src_arm, dst_arm, copied: bool) -> None:
    """The lashes, or a copy of them, are on the character `dst_arm` now (Refit Groom): Make and Remove Eyelashes take
    them for its lashes, unless it has some already, as it has where the copy is next to the lashes it was made from.
    Its lash mesh is hidden in place of the other's."""
    if PROP not in lashes:
        return
    state = lashes[PROP].to_dict()
    hid = bool(state.get("hidden"))
    if not copied:
        _hide_lash_meshes(src_arm, lashes, False)
        if state.get("rest"):
            head = bpy.data.objects.get(state.get("head", ""))
            if head is not None:
                head[PROP_REST_BY] = True
    if lashes_of(dst_arm, but=lashes) is not None:
        del lashes[PROP]
        return
    lashes[PROP] = {"rig": dst_arm.name, "head": lashes.data.surface.name if lashes.data.surface else "", "hidden": []}
    if hid:
        _hide_lash_meshes(dst_arm, lashes, True)


def remove(context, arm) -> bool:
    """Remove the rig's lashes, show its lash mesh again and give back the head's Rest Position if Make Eyelashes
    or Attach Hair turned it on (and no other hair moves with the head). Returns whether there were lashes."""
    obj = lashes_of(arm)
    if obj is None:
        return False
    _hide_lash_meshes(arm, obj, False)
    state = obj[PROP].to_dict()
    head = obj.data.surface or bpy.data.objects.get(state.get("head", ""))
    data = obj.data
    bpy.data.objects.remove(obj)
    if data.users == 0:
        bpy.data.hair_curves.remove(data)
    if head is not None:
        if state.get("rest"):
            head[PROP_REST_BY] = True
        release_rest(head)
    gui.refresh(context)
    return True


# --------------------------------------------------------------------------- operators and panel


class MFB_OT_make_eyelashes(bpy.types.Operator):
    """Grow strand eyelashes along the lid edges of the character's head, attached to it so they close with the
    blink"""
    bl_idname = "mfb.make_eyelashes"
    bl_label = "Make Eyelashes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = context.scene.mfb_eyelash
        try:
            arm = pick_character(context)
            obj, notes = make(context, arm, settings_of(st), st.hide_mesh)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for note in notes:
            self.report({"WARNING"}, note)
        item = next((it for it in context.scene.mfb_groom.items if it.obj == obj), None)
        where = f", group {item.group_id} \"{item.group_name}\" in the Groom Exporter" if item else ""
        self.report({"INFO"}, f"Made {len(obj.data.curves)} eyelashes on {obj.parent.name}{where}. They follow "
                              f"the lids")
        return {"FINISHED"}


class MFB_OT_remove_eyelashes(bpy.types.Operator):
    """Remove the character's strand eyelashes and show its lash mesh again"""
    bl_idname = "mfb.remove_eyelashes"
    bl_label = "Remove Eyelashes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            arm = pick_character(context)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not remove(context, arm):
            self.report({"WARNING"}, f"{arm.name} has no eyelashes from Make Eyelashes")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Removed {arm.name}'s eyelashes")
        return {"FINISHED"}


class MFB_PT_groom_eyelashes(bpy.types.Panel):
    bl_label = "Eyelash Maker"
    bl_idname = "MFB_PT_groom_eyelashes"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = context.scene.mfb_eyelash
        layout = self.layout
        try:
            arm = pick_character(context)
            layout.label(text=arm.name, icon="ARMATURE_DATA")
        except Refused as exc:
            layout.label(text=str(exc), icon="INFO")
        layout.prop(st, "style")
        for lid, label in (("upper", "Upper Lids"), ("lower", "Lower Lids")):
            col = layout.column(align=True)
            col.label(text=label)
            col.prop(st, f"{lid}_count")
            col.prop(st, f"{lid}_length")
            col.prop(st, f"{lid}_curl")
        col = layout.column(align=True)
        col.label(text="Inner to Outer Corner")
        col.prop(st, "inner")
        col.prop(st, "peak")
        col.prop(st, "outer")
        col = layout.column(align=True)
        col.prop(st, "spread")
        col.prop(st, "random")
        col.prop(st, "seed")
        layout.prop(st, "width")
        layout.prop(st, "hide_mesh")
        row = layout.row(align=True)
        row.operator("mfb.make_eyelashes", icon="STRANDS")
        row.operator("mfb.remove_eyelashes", text="", icon="TRASH")


CLASSES = (MFB_EyelashSettings, MFB_OT_make_eyelashes, MFB_OT_remove_eyelashes, MFB_PT_groom_eyelashes)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_eyelash = PointerProperty(type=MFB_EyelashSettings)


def unregister():
    del bpy.types.Scene.mfb_eyelash
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

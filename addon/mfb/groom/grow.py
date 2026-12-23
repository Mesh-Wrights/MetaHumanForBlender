"""Grow Hair (Groom Exporter): start a groom on a character's head from a ready-made region and style.

The regions (scalp, hairline, sideburns, brows, beard, moustache, peach fuzz) are drawn once on the UV layout every
MetaHuman head shares (core/hair_regions.py, data/hair_regions.json), so they land on the same skin of every head.
Grow Hair writes the region's weights into a vertex group on the head, "MFB Hair <Region>", the first time; after
that it grows from the group as it is, so painting the group shapes a hairline or a beard line. Reset Region draws
the group again from the ready-made outline.

The hair is a Blender hair Curves object, as Blender's own hair tools make it: parented to the head with the head's
own space, its surface set to the head and its surface UV map to the head's UV map, each strand carrying its root's
UV (surface_uv_coordinate). It holds the strand width (radius) and goes into the Groom Exporter's list with the
region's group ID and name. Sizes are in millimetres and per cm², so a character assembled in centimetres gets the
same hair. Dense hair (peach fuzz, stubble) shows only a share of its strands in the viewport, through a geometry
nodes modifier that Export Groom turns off while it reads the hair (export.SHARE_TAG): every strand is exported.

Growing the same style on the same head again replaces that hair's strands in place: its modifiers, material and
Groom Exporter settings stay.
"""
from __future__ import annotations

import time

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty

from ..blender import meshio as MIO
from ..blender.bind import character_mesh
from ..blender.build import PROP_ROLE
from ..core import hair_regions as H
from . import attach, export as gexport
from . import ui as gui

PROP_GROW = "mfb_grow"              # on a grown hair object: what grew it (head, style, region, settings)
GROUP_PREFIX = "MFB Hair "          # + the region's label: the vertex group holding the region's weights
SHARE_GROUP = "MFB Viewport Share"  # the node group that hides a share of the strands in the viewport
SHARE_MODIFIER = "Viewport Share"

_DATA: H.Regions | None = None


def data() -> H.Regions:
    global _DATA
    if _DATA is None:
        _DATA = H.load()
    return _DATA


# EnumProperty items: kept here, as Blender needs its item strings to stay referenced
STYLE_ITEMS = tuple((k, s.label, s.description) for k, s in data().styles.items())


def group_name(region: H.Region) -> str:
    return GROUP_PREFIX + region.label


# --------------------------------------------------------------------------- the character


def _has_head(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and character_mesh(obj, "head") is not None


def _poll_armature(_self, obj):
    return _has_head(obj)


def character(context):
    """The armature to grow on: the panel's pick; else the active object's (itself, or the armature it belongs to);
    else the scene's only character with a head."""
    st = context.scene.mfb_grow
    if st.armature is not None:
        return st.armature if _has_head(st.armature) else None
    obj = context.active_object
    while obj is not None:
        if _has_head(obj):
            return obj
        obj = obj.parent
    found = [o for o in context.scene.objects if _has_head(o)]
    return found[0] if len(found) == 1 else None


def _head(context):
    """(armature, head mesh, "") or (None, None, why)."""
    arm = character(context)
    if arm is None:
        return None, None, ("Pick a character in Grow Hair: an armature with an assembled head (Character "
                            "Assembler)")
    head = character_mesh(arm, "head")
    if head.mode == "EDIT" or head.data.is_editmode:
        return None, None, f"{head.name} is in Edit Mode: switch to Object Mode first"
    if not head.data.uv_layers:
        return None, None, f"{head.name} has no UV map: assemble the head again"
    return arm, head, ""


def _uv_layer(me):
    return me.uv_layers.get("UVMap") or me.uv_layers.active or me.uv_layers[0]


def _corners(me):
    """(corner vertex, corner UV, face sizes, skin per face, skin per corner) with the corners face by face."""
    sizes = MIO.read(me.polygons, "loop_total", 1, np.int64)
    starts = MIO.read(me.polygons, "loop_start", 1, np.int64)
    order = np.repeat(starts, sizes) + (np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes))
    lv = MIO.read(me.loops, "vertex_index", 1, np.int64)
    luv = MIO.read(_uv_layer(me).data, "uv", 2, np.float64)
    cv, cuv = lv[order], luv[order]
    skin = H.skin_faces(sizes, cv, cuv)
    return cv, cuv, sizes, skin, np.repeat(skin, sizes), luv


def region_weights(head, region: H.Region) -> np.ndarray:
    """The region's ready-made weight per vertex of the head (its skin only)."""
    cv, cuv, _sizes, _skin, corner_ok, _luv = _corners(head.data)
    return H.vertex_weights(region, len(head.data.vertices), cv, cuv, corner_ok)


def write_group(head, name: str, weights: np.ndarray):
    """(Re)make the vertex group `name` on the head with these weights (in steps of 1/100; 0 left out)."""
    old = head.vertex_groups.get(name)
    if old is not None:
        head.vertex_groups.remove(old)
    group = head.vertex_groups.new(name=name)
    q = np.round(np.clip(weights, 0.0, 1.0) * 100).astype(np.int64)
    for level in np.unique(q[q > 0]).tolist():
        group.add(np.flatnonzero(q == level).tolist(), level / 100.0, "REPLACE")
    return group


def read_group(head, group) -> np.ndarray:
    out = np.zeros(len(head.data.vertices))
    gi = group.index
    for v in head.data.vertices:
        for g in v.groups:
            if g.group == gi:
                out[v.index] = g.weight
                break
    return out


def head_scale(head) -> float:
    return float(np.cbrt(abs(np.linalg.det(np.array(head.matrix_world)[:3, :3])))) or 1.0


def units_per_mm(context, head) -> float:
    """The head's local units in one millimetre: metres or centimetres (the scene's unit scale), and the head's
    own scale."""
    metres_per_unit = float(context.scene.unit_settings.scale_length) or 1.0
    return 0.001 / (metres_per_unit * head_scale(head))


# --------------------------------------------------------------------------- the viewport share


def share_group():
    """The node group that deletes a random share of the curves (Share: the share kept)."""
    ng = bpy.data.node_groups.get(SHARE_GROUP)
    if ng is not None and ng.get(gexport.SHARE_TAG):
        return ng
    ng = bpy.data.node_groups.new(SHARE_GROUP, "GeometryNodeTree")
    ng[gexport.SHARE_TAG] = True
    if hasattr(ng, "is_modifier"):
        ng.is_modifier = True
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    share = ng.interface.new_socket("Share", in_out="INPUT", socket_type="NodeSocketFloat")
    share.default_value, share.min_value, share.max_value = 1.0, 0.0, 1.0
    seed = ng.interface.new_socket("Seed", in_out="INPUT", socket_type="NodeSocketInt")
    seed.default_value = 0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = ng.nodes, ng.links
    gi = nodes.new("NodeGroupInput")
    go = nodes.new("NodeGroupOutput")
    hide = nodes.new("ShaderNodeMath")
    hide.operation = "SUBTRACT"
    hide.inputs[0].default_value = 1.0
    rnd = nodes.new("FunctionNodeRandomValue")
    rnd.data_type = "BOOLEAN"
    delete = nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "CURVE"
    gi.location, hide.location, rnd.location, delete.location, go.location = (
        (-600, 0), (-400, -150), (-200, -150), (0, 0), (200, 0))
    links.new(gi.outputs["Share"], hide.inputs[1])
    links.new(hide.outputs[0], next(s for s in rnd.inputs if s.name == "Probability"))
    links.new(gi.outputs["Seed"], next(s for s in rnd.inputs if s.name == "Seed"))
    links.new(gi.outputs["Geometry"], delete.inputs["Geometry"])
    links.new(next(s for s in rnd.outputs if s.type == "BOOLEAN"), delete.inputs["Selection"])
    links.new(delete.outputs["Geometry"], go.inputs[0])
    return ng


def _socket_id(ng, name: str) -> str:
    return next(i.identifier for i in ng.interface.items_tree
                if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name)


def _set_input(mod, ident: str, value) -> None:
    """Set a geometry nodes modifier's input: Blender 5 keeps them under mod.properties.inputs, Blender 4 as the
    modifier's ID properties."""
    props = getattr(mod, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        getattr(props.inputs, ident).value = value
    else:
        mod[ident] = value


def _get_input(mod, ident: str, default):
    props = getattr(mod, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        item = getattr(props.inputs, ident, None)
        return item.value if item is not None else default
    return mod.get(ident, default)


def set_viewport_share(obj, share: float) -> None:
    """Show `share` of the hair's strands in the viewport (all at 1: the modifier goes)."""
    mods = [m for m in obj.modifiers if m.type == "NODES" and m.node_group and m.node_group.get(gexport.SHARE_TAG)]
    if share >= 0.999:
        for m in mods:
            obj.modifiers.remove(m)
        return
    ng = share_group()
    mod = mods[0] if mods else obj.modifiers.new(SHARE_MODIFIER, "NODES")
    mod.node_group = ng
    _set_input(mod, _socket_id(ng, "Share"), float(max(share, 0.0)))
    mod.show_render = False
    obj.update_tag()


def viewport_share(obj) -> float:
    for m in obj.modifiers:
        if m.type == "NODES" and m.node_group and m.node_group.get(gexport.SHARE_TAG) and m.show_viewport:
            return float(_get_input(m, _socket_id(m.node_group, "Share"), 1.0))
    return 1.0


# --------------------------------------------------------------------------- growing


def _find_grown(context, head, style: str, but=None):
    """The hair of this style grown on `head` (not `but`): by its surface, or by the head's name where that is gone or
    is the character's body (Attach Hair)."""
    for o in context.scene.objects:
        rec = o.get(PROP_GROW)
        if o.type != "CURVES" or o == but or not rec or rec.get("style") != style:
            continue
        surface = o.data.surface
        if surface == head or (rec.get("head") == head.name
                               and (surface is None or surface.get(PROP_ROLE) == "body")):
            return o
    return None


def moved(context, hair, head) -> None:
    """The grown hair, or a copy of it, is on `head` now (Refit Groom): growing its style there grows it again, unless
    that head has hair of the style already, as it has where the copy is next to the hair it was made from."""
    record = hair.get(PROP_GROW)
    if record is None:
        return
    if _find_grown(context, head, record.get("style"), but=hair) is not None:
        del hair[PROP_GROW]
    else:
        record["head"] = head.name


def _curves_data(name: str, grown: H.Grown, head, uv_name: str):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves(grown.sizes.tolist())
    cd.position_data.foreach_set("vector", grown.positions.astype(np.float32).ravel())
    r = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", grown.radius.astype(np.float32))
    uv = cd.attributes.get("surface_uv_coordinate") or cd.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    uv.data.foreach_set("vector", grown.root_uv.astype(np.float32).ravel())
    cd.surface = head
    cd.surface_uv_map = uv_name
    return cd


def grow(context, style_name: str, *, density=None, length_mm=None, width_mm=None, share=None, seed=0):
    """Grow a style on the picked character's head. Returns (hair object, strands, message); raises ValueError
    (nothing changed) when it can't."""
    arm, head, why = _head(context)
    if head is None:
        raise ValueError(why)
    regs = data()
    style = regs.styles.get(style_name)
    if style is None:
        raise ValueError(f"Unknown hair style {style_name}")
    region = regs.regions[style.region]
    old = _find_grown(context, head, style_name)
    if old is not None and old.mode != "OBJECT":
        raise ValueError(f"{old.name} is in {old.mode.replace('_', ' ').title()} Mode: switch to Object Mode first")
    me = head.data
    t0 = time.perf_counter()
    cv, cuv, _sizes, skin, corner_ok, luv = _corners(me)
    gname = group_name(region)
    group = head.vertex_groups.get(gname)
    weights = read_group(head, group) if group is not None else H.vertex_weights(region, len(me.vertices), cv, cuv,
                                                                                    corner_ok)
    me.calc_loop_triangles()
    tris = MIO.triangles(me)
    tri_loops = MIO.read(me.loop_triangles, "loops", 3, np.int64)
    tri_face = MIO.read(me.loop_triangles, "polygon_index", 1, np.int64)
    positions = MIO.basis_positions(me, np.float64)
    grown = H.grow(style, region, positions, tris, luv[tri_loops], weights, unit_mm=units_per_mm(context, head),
                   tri_ok=skin[tri_face], density=density, length_mm=length_mm, width_mm=width_mm, seed=seed)
    n = len(grown.sizes)
    if not n:
        raise ValueError(f"No strands to grow: {head.name}'s vertex group {gname} has no weight on the skin. Paint "
                         f"it, or click Reset Region")
    # every check passed: from here on the scene changes
    if group is None:
        write_group(head, gname, weights)
    uv_name = _uv_layer(me).name
    name = f"{arm.name} {style.label}"
    cd = _curves_data(name, grown, head, uv_name)
    if old is not None:
        prev = old.data
        for mat in prev.materials:              # the materials the user gave the hair stay
            cd.materials.append(mat)
        old.data = cd
        if prev.users == 0:
            bpy.data.hair_curves.remove(prev)
        obj = old
        if any(attach.deforms_on_surface(m) for m in obj.modifiers):
            attach.need_rest(head)              # it was attached to the body: it moves with the head now
    else:
        obj = bpy.data.objects.new(name, cd)
        coll = head.users_collection[0] if head.users_collection else context.scene.collection
        coll.objects.link(obj)
        obj.parent = head
        obj.matrix_parent_inverse.identity()
        obj.matrix_basis.identity()
    share = style.viewport_share if share is None else share
    set_viewport_share(obj, share)
    obj[PROP_GROW] = {"head": head.name, "style": style_name, "region": region.name, "seed": int(seed),
                      "density": float(style.density if density is None else density),
                      "length_mm": float(style.length_mm if length_mm is None else length_mm),
                      "width_mm": float(style.width_mm if width_mm is None else width_mm)}
    _list(context, obj, region, new=old is None)
    secs = time.perf_counter() - t0
    shown = f", {share:.0%} shown in the viewport (Export Groom writes all)" if share < 0.999 else ""
    msg = (f"{'Replaced' if old is not None else 'Grew'} {obj.name}: {n:,} strands over {grown.area_cm2:.0f} cm² "
           f"of {head.name} (vertex group {gname}){shown}, in {secs:.1f} s")
    return obj, n, msg


def _group_id(items, obj, region: H.Region) -> int:
    """The region's group ID for new hair: the one its group has in the list, else the region's own, or if another
    group has that, the first free one past the regions' own."""
    others = [it for it in items if it.obj != obj]
    same = next((it.group_id for it in others if it.group_name == region.group_name), None)
    if same is not None:
        return same
    taken = {it.group_id for it in others}
    if region.group_id not in taken:
        return region.group_id
    taken |= {r.group_id for r in data().regions.values()}
    return next(i for i in range(len(taken) + 1) if i not in taken)


def _list(context, obj, region: H.Region, new: bool) -> None:
    """Put the hair in the Groom Exporter's list; a new one gets the region's group ID and name."""
    gui.refresh(context)
    items = context.scene.mfb_groom.items
    for it in items:
        if it.obj == obj:
            if new:
                it.group_id, it.group_name, it.guides = _group_id(items, obj, region), region.group_name, False
            break


# --------------------------------------------------------------------------- UI


def _style_changed(self, _context):
    s = data().styles.get(self.style)
    if s is not None:
        self.density, self.length_mm, self.width_mm, self.viewport_share = (s.density, s.length_mm, s.width_mm,
                                                                            s.viewport_share)


class MFB_GrowSettings(bpy.types.PropertyGroup):
    armature: PointerProperty(type=bpy.types.Object, poll=_poll_armature, name="Character",
                              description="The character to grow hair on (an armature with an assembled head). "
                                          "Empty: the active object's, or the scene's only one")
    style: EnumProperty(name="Style", items=STYLE_ITEMS, update=_style_changed,
                        description="The region and the starting density, length and width")
    density: FloatProperty(name="Density", default=120.0, min=0.1, soft_max=1000.0,
                           description="Strands per cm² where the region's weight is 1")
    length_mm: FloatProperty(name="Length (mm)", default=40.0, min=0.1, soft_max=500.0,
                             description="Average strand length; each strand varies a little")
    width_mm: FloatProperty(name="Width (mm)", default=0.07, min=0.001, soft_max=1.0, precision=3,
                            description="Strand width at the root; it thins toward the tip")
    viewport_share: FloatProperty(name="Viewport Share", default=0.5, min=0.01, max=1.0, subtype="FACTOR",
                                  description="Share of the strands shown in the viewport. Export Groom writes "
                                              "every strand")
    seed: IntProperty(name="Seed", default=0, min=0, description="Change it for another random spread of roots")


class MFB_OT_groom_grow(bpy.types.Operator):
    """Grow hair on the character's head from a ready-made region (or its painted vertex group), with the style's
    direction and the density, length and width set here. Growing the same style again replaces that hair"""
    bl_idname = "mfb.groom_grow"
    bl_label = "Grow Hair"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "PAINT_WEIGHT", "SCULPT_CURVES"}

    def execute(self, context):
        st = context.scene.mfb_grow
        win = context.window
        if win:
            win.cursor_set("WAIT")
        try:
            obj, _n, msg = grow(context, st.style, density=st.density, length_mm=st.length_mm,
                                width_mm=st.width_mm, share=st.viewport_share, seed=st.seed)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            if win:
                win.cursor_set("DEFAULT")
        self.report({"INFO"}, msg)
        return {"FINISHED"}


def _region_of(context):
    s = data().styles.get(context.scene.mfb_grow.style)
    return data().regions[s.region] if s else None


class MFB_OT_groom_region_reset(bpy.types.Operator):
    """Draw the style's region again from its ready-made outline into the head's vertex group (MFB Hair <Region>),
    replacing what was painted there"""
    bl_idname = "mfb.groom_region_reset"
    bl_label = "Reset Region"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _arm, head, why = _head(context)
        region = _region_of(context)
        if head is None or region is None:
            self.report({"ERROR"}, why or "Pick a hair style")
            return {"CANCELLED"}
        w = region_weights(head, region)
        write_group(head, group_name(region), w)
        self.report({"INFO"}, f"{head.name}: {group_name(region)} drawn from the ready-made {region.label} region "
                              f"({int((w > 0).sum())} vertices). Grow Hair again to use it")
        return {"FINISHED"}


class MFB_OT_groom_region_paint(bpy.types.Operator):
    """Paint the style's region on the head in Weight Paint: the vertex group MFB Hair <Region>, made from the
    ready-made outline if the head has none. Grow Hair again to grow from what you painted"""
    bl_idname = "mfb.groom_region_paint"
    bl_label = "Paint Region"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "PAINT_WEIGHT"}

    def execute(self, context):
        _arm, head, why = _head(context)
        region = _region_of(context)
        if head is None or region is None:
            self.report({"ERROR"}, why or "Pick a hair style")
            return {"CANCELLED"}
        if context.view_layer.objects.get(head.name) != head or head.hide_get() or head.hide_viewport:
            self.report({"ERROR"}, f"{head.name} is hidden: show it to paint it")
            return {"CANCELLED"}
        gname = group_name(region)
        group = head.vertex_groups.get(gname) or write_group(head, gname, region_weights(head, region))
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in context.selected_objects:
            o.select_set(False)
        head.select_set(True)
        context.view_layer.objects.active = head
        head.vertex_groups.active_index = group.index
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        self.report({"INFO"}, f"Painting {gname} on {head.name}. Grow Hair again to grow from it")
        return {"FINISHED"}


class MFB_PT_groom_grow(bpy.types.Panel):
    bl_label = "Grow Hair"
    bl_idname = "MFB_PT_groom_grow"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = context.scene.mfb_grow
        layout = self.layout
        layout.prop(st, "armature")
        arm = character(context)
        if arm is None:
            layout.label(text="Assemble a character with a head first", icon="INFO")
        layout.prop(st, "style")
        col = layout.column(align=True)
        col.prop(st, "density")
        col.prop(st, "length_mm")
        col.prop(st, "width_mm")
        col.prop(st, "viewport_share", slider=True)
        col.prop(st, "seed")
        row = layout.row(align=True)
        row.enabled = arm is not None
        row.operator(MFB_OT_groom_region_paint.bl_idname, icon="BRUSH_DATA")
        row.operator(MFB_OT_groom_region_reset.bl_idname, icon="LOOP_BACK")
        row = layout.row()
        row.enabled = arm is not None
        row.scale_y = 1.3
        row.operator(MFB_OT_groom_grow.bl_idname, icon="CURVES_DATA")


CLASSES = (MFB_GrowSettings, MFB_OT_groom_grow, MFB_OT_groom_region_reset, MFB_OT_groom_region_paint,
           MFB_PT_groom_grow)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_grow = PointerProperty(type=MFB_GrowSettings)


def unregister():
    del bpy.types.Scene.mfb_grow
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

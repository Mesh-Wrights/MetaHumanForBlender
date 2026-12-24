"""Strand Look (Groom Exporter -> Strand Look): width, colour, roughness and clump IDs on hair, as Unreal reads them.

Each hair Curves object keeps its own settings (`Object.mfb_strand_look`). Apply Strand Look writes them to the hair
as Blender attributes, which the Groom Exporter (export.py) turns into Unreal's groom attributes:
    radius     (point, float)       -> the Alembic widths (diameter), which Unreal stores as groom_width
    color      (point, float colour) -> groom_color
    roughness  (point, float)        -> groom_roughness
    clump_id   (curve, int)          -> groom_clumpid
The maths is in core/strand_look.py. The attributes sit on the hair itself, so modifiers that keep the strands
(Blender's Clump, Frizz, Smooth...) carry them through to the export.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty

from ..core import strand_look as SL
from . import export as gexport

GUIDE_INDEX = "guide_curve_index"          # stored by Blender's Create Guide Index Map / Clump Hair Curves nodes

CLUMP_SOURCES = (
    ("GUIDES", "Nearest Guide", "Each strand joins the guide curve whose root is nearest its root"),
    ("NODE", "Clump Node", "From Blender's Clump Hair Curves or Create Guide Index Map node on this hair "
                           f"(the '{GUIDE_INDEX}' attribute)"),
    ("COUNT", "Count", "Split the hair into this many clumps spread evenly over the roots"),
)


def _is_hair(_self, obj):
    return obj.type == "CURVES"


class MFB_StrandLook(bpy.types.PropertyGroup):
    use_width: BoolProperty(name="Width", default=True, description="Set the strand width from root to tip")
    root_width_mm: FloatProperty(name="Root Width (mm)", default=0.08, min=0.0, soft_max=0.5, precision=3,
                                 description="Strand width (diameter) at the root, in millimetres")
    tip_width_mm: FloatProperty(name="Tip Width (mm)", default=0.02, min=0.0, soft_max=0.5, precision=3,
                                description="Strand width at the tip, in millimetres")
    taper_start: FloatProperty(name="Taper Start", default=0.6, min=0.0, max=1.0, subtype="FACTOR",
                               description="Where along the strand the width starts to narrow (0 root, 1 tip)")

    use_colour: BoolProperty(name="Colour", default=True, description="Set the strand colour")
    colour: FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                default=(0.05, 0.025, 0.012), description="Colour at the root")
    tip_colour: FloatVectorProperty(name="Tip Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                    default=(0.05, 0.025, 0.012),
                                    description="Colour at the tip: the colour changes from root to tip")
    colour_variation: FloatProperty(name="Variation", default=0.15, min=0.0, max=1.0, subtype="FACTOR",
                                    description="How much lighter or darker each strand may be")
    greys: FloatProperty(name="Greys", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                         description="Share of strands that are grey")
    grey_colour: FloatVectorProperty(name="Grey", subtype="COLOR", size=3, min=0.0, max=1.0,
                                     default=(0.45, 0.45, 0.45), description="Colour of the grey strands")

    use_roughness: BoolProperty(name="Roughness", default=True, description="Set the strand roughness")
    roughness: FloatProperty(name="Roughness", default=0.3, min=0.0, max=1.0, subtype="FACTOR",
                             description="Roughness at the root")
    tip_roughness: FloatProperty(name="Tip Roughness", default=0.3, min=0.0, max=1.0, subtype="FACTOR",
                                 description="Roughness at the tip")
    roughness_variation: FloatProperty(name="Variation", default=0.05, min=0.0, max=0.5, subtype="FACTOR",
                                       description="How much rougher or smoother each strand may be")

    use_clumps: BoolProperty(name="Clumps", default=False, description="Give each strand a clump ID")
    clump_source: EnumProperty(name="From", items=CLUMP_SOURCES, default="GUIDES")
    clump_guides: PointerProperty(type=bpy.types.Object, poll=_is_hair, name="Guides",
                                  description="Hair Curves object whose strands are the clump guides")
    clump_count: IntProperty(name="Clumps", default=200, min=1, max=10000, soft_max=2000,
                             description="How many clumps (thousands take a few seconds on dense hair)")

    seed: IntProperty(name="Seed", default=0, min=0, description="Change it for another random spread of the "
                                                                  "variation, greys and clumps")


class Refused(Exception):
    """Nothing was changed; the message says why and what to do."""


def selected_hair(context) -> list[bpy.types.Object]:
    """The selected hair Curves objects and the active one, the active one first, selected or not: the panel shows
    its settings, so they are the look Apply Strand Look sets on all of them."""
    hair = [o for o in context.selected_objects if o.type == "CURVES"]
    act = context.active_object
    if act is not None and act.type == "CURVES":
        if act in hair:
            hair.remove(act)
        hair.insert(0, act)
    return hair


def _copy_settings(src: MFB_StrandLook, dst: MFB_StrandLook) -> None:
    for prop in src.bl_rna.properties:
        if prop.identifier not in {"rna_type", "name"} and not prop.is_readonly:
            setattr(dst, prop.identifier, getattr(src, prop.identifier))


def _shape(cd) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(cd.curves) + 1, np.int32)
    if len(cd.curves):
        cd.curve_offset_data.foreach_get("value", offsets)
    pos = np.zeros(len(cd.points) * 3, np.float32)
    cd.position_data.foreach_get("vector", pos)
    return np.diff(offsets).astype(np.int64), pos.reshape(-1, 3).astype(np.float64)


def _roots_world(obj, depsgraph) -> np.ndarray:
    ev = obj.evaluated_get(depsgraph)
    sizes, pos = _shape(ev.data)
    mw = np.array(ev.matrix_world, np.float64)
    roots = pos[SL.starts(sizes)] if len(sizes) else np.zeros((0, 3))
    return roots @ mw[:3, :3].T + mw[:3, 3]


def _guide_index(obj, depsgraph, n_curves: int) -> np.ndarray:
    """Blender's guide map from the evaluated hair: per strand, the index of its guide strand."""
    ev = obj.evaluated_get(depsgraph)
    a = ev.data.attributes.get(GUIDE_INDEX)
    if a is None or a.domain not in {"CURVE", "POINT"}:
        raise Refused(f"{obj.name} has no '{GUIDE_INDEX}' attribute: add Blender's Clump Hair Curves or Create "
                      "Guide Index Map node to the hair (Add Modifier > Hair), or pick another clump source")
    if len(ev.data.curves) != n_curves:
        raise Refused(f"{obj.name}'s modifiers make {len(ev.data.curves)} strands from {n_curves}, so their clumps "
                      f"can't be matched to the strands: apply {', '.join(gexport.shapers(obj))} first, or pick "
                      "another clump source")
    vals = np.zeros(len(a.data), np.int64)
    a.data.foreach_get("value", vals)
    if a.domain == "POINT":
        sizes, _pos = _shape(ev.data)
        vals = vals[SL.starts(sizes)]
    return vals


def _set(cd, name: str, dtype: str, domain: str, key: str, values: np.ndarray) -> None:
    a = cd.attributes.get(name)
    if a is not None and (a.data_type != dtype or a.domain != domain):
        cd.attributes.remove(a)
        a = None
    if a is None:
        a = cd.attributes.new(name, dtype, domain)
    a.data.foreach_set(key, values.ravel())


def look_values(obj, look: MFB_StrandLook, depsgraph) -> dict:
    """What Apply Strand Look writes to `obj`: {attribute name: values}. Raises Refused and changes nothing when
    a part can't be worked out."""
    cd = obj.data
    sizes, pos = _shape(cd)
    if not len(sizes):
        raise Refused(f"{obj.name} has no strands")
    t = SL.strand_parameter(sizes, pos)
    out = {}
    if look.use_width:
        mw = np.array(obj.matrix_world, np.float64)
        scale = float(np.cbrt(abs(np.linalg.det(mw[:3, :3])))) or 1.0
        width_mm = SL.taper_width(t, look.root_width_mm, look.tip_width_mm, look.taper_start)
        units = gexport.metres_per_unit()
        out["radius"] = (width_mm / 2000.0 / units / scale).astype(np.float32)  # in the object's own scale
    if look.use_colour:
        rgb = SL.strand_colours(sizes, t, SL.ColourLook(tuple(look.colour), tuple(look.tip_colour),
                                                         look.colour_variation, look.greys, tuple(look.grey_colour),
                                                         look.seed))
        out["color"] = np.hstack([rgb, np.ones((len(rgb), 1))]).astype(np.float32)
    if look.use_roughness:
        out["roughness"] = SL.strand_roughness(sizes, t, SL.RoughnessLook(
            look.roughness, look.tip_roughness, look.roughness_variation, look.seed)).astype(np.float32)
    if look.use_clumps:
        if look.clump_source == "GUIDES":
            g = look.clump_guides
            if g is None:
                raise Refused("Pick the guide curves for the clumps (Guides), or another clump source")
            if g == obj:
                raise Refused(f"{obj.name} can't be its own clump guides: pick the guide curves")
            groots = _roots_world(g, depsgraph)
            if not len(groots):
                raise Refused(f"The guides {g.name} have no strands")
            if len(groots) > SL.MAX_CLUMP_ID + 1:
                raise Refused(f"{g.name} has {len(groots)} strands: Unreal keeps up to {SL.MAX_CLUMP_ID + 1} clumps")
            mw = np.array(obj.matrix_world, np.float64)
            roots = pos[SL.starts(sizes)] @ mw[:3, :3].T + mw[:3, 3]
            ids = SL.clumps_from_guides(roots, groots)
        elif look.clump_source == "NODE":
            ids = SL.compact_ids(_guide_index(obj, depsgraph, len(sizes)))
        else:
            ids = SL.clumps_by_count(pos[SL.starts(sizes)], look.clump_count, look.seed)
        out["clump_id"] = ids.astype(np.int32)
    return out


ATTRS = {"radius": ("FLOAT", "POINT", "value"), "color": ("FLOAT_COLOR", "POINT", "color"),
         "roughness": ("FLOAT", "POINT", "value"), "clump_id": ("INT", "CURVE", "value")}


def apply_look(obj, values: dict) -> None:
    cd = obj.data
    for name, vals in values.items():
        dtype, domain, key = ATTRS[name]
        _set(cd, name, dtype, domain, key, vals)
    if "color" in values:
        try:
            cd.color_attributes.active_color_name = "color"     # what viewport colour by attribute shows
        except (AttributeError, TypeError):
            pass
    cd.update_tag()


class MFB_OT_strand_look_apply(bpy.types.Operator):
    """Set width, colour, roughness and clump IDs on the selected hair from the active hair's Strand Look settings.
    Export Groom writes them for Unreal"""
    bl_idname = "mfb.strand_look_apply"
    bl_label = "Apply Strand Look"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode")
            return False
        return True

    def execute(self, context):
        hairs = selected_hair(context)
        if not hairs:
            self.report({"ERROR"}, "Select the hair Curves objects to set the look on")
            return {"CANCELLED"}
        src = hairs[0].mfb_strand_look
        if not (src.use_width or src.use_colour or src.use_roughness or src.use_clumps):
            self.report({"ERROR"}, "Tick Width, Colour, Roughness or Clumps to set")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, len(hairs))
        try:
            planned, made = [], {}
            with gexport.as_made([*hairs, src.clump_guides]):    # every strand, at rest: as the strands are stored
                depsgraph = context.evaluated_depsgraph_get()
                for i, obj in enumerate(hairs):        # work everything out first: a refusal changes nothing
                    planned.append((obj, look_values(obj, src, depsgraph)))
                    made[obj] = len(obj.evaluated_get(depsgraph).data.curves)
                    wm.progress_update(i + 1)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        notes = []
        for obj, vals in planned:
            if obj != hairs[0]:
                _copy_settings(src, obj.mfb_strand_look)   # each hair keeps the look it was given
            apply_look(obj, vals)
            if made[obj] != len(obj.data.curves):
                notes.append(f"{obj.name}'s modifiers make {made[obj]} strands from {len(obj.data.curves)}: check the "
                             f"look on what they make, or apply {', '.join(gexport.shapers(obj))} first")
        parts = [p for p, on in (("width", src.use_width), ("colour", src.use_colour),
                                 ("roughness", src.use_roughness), ("clumps", src.use_clumps)) if on]
        names = ", ".join(o.name for o in hairs)
        msg = f"Set {', '.join(parts)} on {names}"
        if "clump_id" in planned[0][1]:
            msg += f" ({len(np.unique(planned[0][1]['clump_id']))} clumps on {hairs[0].name})"
        self.report({"WARNING"} if notes else {"INFO"}, msg + (". " + "; ".join(notes) if notes else ""))
        return {"FINISHED"}


class MFB_PT_groom_strand_look(bpy.types.Panel):
    bl_label = "Strand Look"
    bl_idname = "MFB_PT_groom_strand_look"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if obj is None or obj.type != "CURVES":
            layout.label(text="Select a hair Curves object", icon="INFO")
            return
        look = obj.mfb_strand_look
        layout.label(text=obj.name, icon="CURVES_DATA")

        box = layout.box()
        box.prop(look, "use_width")
        col = box.column(align=True)
        col.active = look.use_width
        col.prop(look, "root_width_mm")
        col.prop(look, "tip_width_mm")
        col.prop(look, "taper_start", slider=True)

        box = layout.box()
        box.prop(look, "use_colour")
        col = box.column(align=True)
        col.active = look.use_colour
        col.prop(look, "colour")
        col.prop(look, "tip_colour")
        col.prop(look, "colour_variation", slider=True)
        col.prop(look, "greys", slider=True)
        row = col.row()
        row.active = look.greys > 0.0
        row.prop(look, "grey_colour")

        box = layout.box()
        box.prop(look, "use_roughness")
        col = box.column(align=True)
        col.active = look.use_roughness
        col.prop(look, "roughness", slider=True)
        col.prop(look, "tip_roughness", slider=True)
        col.prop(look, "roughness_variation", slider=True)
        note = box.column(align=True)
        note.scale_y = 0.8
        note.label(text="MetaHuman's hair material uses its own", icon="INFO")
        note.label(text="Melanin, Redness, Dye and Roughness:")
        note.label(text="colour and roughness show in materials")
        note.label(text="that read the Hair Attributes node.")

        box = layout.box()
        box.prop(look, "use_clumps")
        col = box.column(align=True)
        col.active = look.use_clumps
        col.prop(look, "clump_source", text="")
        if look.clump_source == "GUIDES":
            col.prop(look, "clump_guides")
        elif look.clump_source == "COUNT":
            col.prop(look, "clump_count")

        layout.prop(look, "seed")
        layout.operator("mfb.strand_look_apply", icon="BRUSH_DATA")


CLASSES = (MFB_StrandLook, MFB_OT_strand_look_apply, MFB_PT_groom_strand_look)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.mfb_strand_look = PointerProperty(type=MFB_StrandLook)


def unregister():
    del bpy.types.Object.mfb_strand_look
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

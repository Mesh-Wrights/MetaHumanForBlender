"""Physics Guides: make the guide strands Unreal's hair physics simulates, from a groom, and optionally write which
guides each strand follows. The maths is in core/groom_guides.py; this is the Blender side and the export hook.

- Make Guides puts the guides of each selected hair object in a Curves object of their own (`<hair>_guides`),
  parented to the hair, on the same surface, listed in the Groom Exporter as guides with the hair's group ID and
  name. Making them again replaces that object's curves.
- Write Guide Weights stores on the hair, per strand (curve domain), the indices of its three nearest guides within
  the guides object (IDS_ATTR) and their weights (WEIGHTS_ATTR); the hair's GUIDES property names the guides object.
- Export Groom (`export_links`) turns the indices into the groom_id the guides get in the file and writes Epic's
  groom_closest_guides and groom_guide_weights. Unreal 5.7 uses them only when the group's guides are imported
  (its default Guide Type, Imported Guides) and the strands have groom_id; once any strand in a file has them,
  every strand is read with them, so the exporter refuses a file where only some hair has them.
"""
from __future__ import annotations

import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty

from ..core import groom_guides as core
from . import attach, export as gexport

GUIDES_FOR = "mfb_guides_for"       # on a guides object: the hair it was made from
GUIDES = "mfb_guides"               # on hair: its guides object
IDS_ATTR = "mfb_closest_guides"     # on hair, per strand: indices of its nearest guides within GUIDES (3 floats)
WEIGHTS_ATTR = "mfb_guide_weights"  # on hair, per strand: their weights (3 floats)


class Refused(Exception):
    """A refusal to show the user as it is; nothing was changed."""


class MFB_GroomGuideSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name="Guides",
        items=(("DENSITY", "Per cm²", "A number of guides per square centimetre of the area the hair's roots cover"),
               ("TOTAL", "Total", "A number of guides for each hair object")),
        default="DENSITY")
    per_cm2: FloatProperty(name="Guides per cm²", default=2.0, min=0.01, soft_max=20.0,
                           description="Guides per square centimetre of the area the roots cover")
    total: IntProperty(name="Guides", default=1000, min=1, description="Guides for each hair object")
    points: IntProperty(name="Points per Guide", default=16, min=2, max=64,
                        description="Points of each guide. Unreal resamples guides to its physics' "
                                    "Points per Curve (4 to 32) anyway")
    write_weights: BoolProperty(
        name="Write Guide Weights", default=False,
        description="Also store the three nearest guides of each strand and their weights, so Unreal moves the hair "
                    "with the guides you made rather than its own pick")
    include_rare: BoolProperty(
        name="Brows, Lashes and Fuzz", default=False,
        description="Make guides for eyebrows, eyelashes and peach fuzz too. They are rarely simulated, so they are "
                    "left out unless this is on")


def _settings(context) -> MFB_GroomGuideSettings:
    return context.scene.mfb_groom_guides


# --------------------------------------------------------------------------- reading


def read_strands(obj, depsgraph) -> tuple[np.ndarray, np.ndarray, float]:
    """Curve sizes, point positions in world space (Blender units) and the median radius, as evaluated."""
    ev = obj.evaluated_get(depsgraph)
    c = ev.data
    n_curves, n_points = len(c.curves), len(c.points)
    offs = np.zeros(n_curves + 1, np.int32)
    if n_curves:
        c.curve_offset_data.foreach_get("value", offs)
    local = np.zeros(n_points * 3, np.float32)
    if n_points:
        c.position_data.foreach_get("vector", local)
    mw = np.array(ev.matrix_world, np.float64)
    world = local.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    radius = 0.0
    ra = c.attributes.get("radius")
    if ra is not None and ra.domain == "POINT" and n_points:
        r = np.zeros(n_points, np.float32)
        ra.data.foreach_get("value", r)
        radius = float(np.median(r))
    return np.diff(offs).astype(np.int64), world, radius


def _read_vec(attrs, name: str, n: int) -> np.ndarray | None:
    a = attrs.get(name)
    if a is None or a.domain != "CURVE" or a.data_type != "FLOAT_VECTOR" or len(a.data) != n:
        return None
    out = np.zeros(n * 3, np.float32)
    a.data.foreach_get("vector", out)
    return out.reshape(n, 3)


def is_guides(obj, context=None) -> bool:
    """Made by Make Guides, or marked as guides in the Groom Exporter's list."""
    if obj is None or obj.type != "CURVES":
        return False
    if obj.get(GUIDES_FOR) is not None:
        return True
    if context is not None and hasattr(context.scene, "mfb_groom"):
        return any(it.obj == obj and it.guides for it in context.scene.mfb_groom.items)
    return False


def linked_guides(hair):
    g = hair.get(GUIDES)
    return g if isinstance(g, bpy.types.Object) and g.type == "CURVES" else None


def has_weights(hair) -> bool:
    a = hair.data.attributes
    return a.get(IDS_ATTR) is not None and a.get(WEIGHTS_ATTR) is not None


# --------------------------------------------------------------------------- making guides


def _list_items(context, *objs):
    """The Groom Exporter's rows of these objects (None for one not listed), refreshing the list once if needed.
    Looked up together: a refresh rebuilds the rows, so a row found before it would no longer be valid."""
    from . import ui as gui
    s = context.scene.mfb_groom
    if any(all(i.obj != o for i in s.items) for o in objs):
        gui.refresh(context)
    return [next((i for i in s.items if i.obj == o), None) for o in objs]


def _store_guides(context, hair, sizes: np.ndarray, world: np.ndarray, radius: float):
    """The guides as the hair's guides object, made or replaced; listed as guides in the hair's group."""
    inv = np.array(hair.matrix_world.inverted(), np.float64)
    local = world @ inv[:3, :3].T + inv[:3, 3]
    cd = bpy.data.hair_curves.new(f"{hair.name}_guides")
    cd.add_curves(sizes.tolist())
    cd.set_types(type="POLY")
    cd.position_data.foreach_set("vector", local.astype(np.float32).ravel())
    ra = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.full(len(local), radius or 0.0001 / gexport.metres_per_unit(), np.float32))
    if hair.data.surface is not None:
        cd.surface = hair.data.surface
        cd.surface_uv_map = hair.data.surface_uv_map
    for m in hair.data.materials:
        cd.materials.append(m)
    obj = linked_guides(hair)
    if obj is not None and obj.get(GUIDES_FOR) == hair:
        old = obj.data
        obj.data = cd
        if old.users == 0:
            bpy.data.hair_curves.remove(old)
    else:
        obj = bpy.data.objects.new(f"{hair.name}_guides", cd)
        for coll in hair.users_collection or (context.scene.collection,):
            coll.objects.link(obj)
        obj.parent = hair                    # a new object's matrices are identity: it sits on the hair
        obj[GUIDES_FOR] = hair
        hair[GUIDES] = obj
    hi, gi = _list_items(context, hair, obj)
    if gi is not None:
        gi.guides = True
        if hi is not None:
            gi.group_id, gi.group_name, gi.include = hi.group_id, hi.group_name, hi.include
    return obj


def write_weights(context, hair, guides_obj) -> int:
    """Store each strand's three nearest guides and their weights on the hair. Returns the number of strands."""
    with gexport.as_made([hair, guides_obj]):
        dg = context.evaluated_depsgraph_get()
        hs, hp, _ = read_strands(hair, dg)
        gs, gp, _ = read_strands(guides_obj, dg)
    if not len(gs):
        raise Refused(f"{guides_obj.name} has no curves: make guides first")
    if len(hs) != len(hair.data.curves):
        raise Refused(f"{hair.name}: its modifiers change the number of strands ({len(hair.data.curves)} to "
                      f"{len(hs)}), so guide weights can't be stored on it. Apply {', '.join(gexport.shapers(hair))} "
                      "first")
    idx, w = core.nearest_guides(hs, hp, gs, gp)
    attrs = hair.data.attributes
    for name, vals in ((IDS_ATTR, idx.astype(np.float32)), (WEIGHTS_ATTR, w.astype(np.float32))):
        a = attrs.get(name)
        if a is not None and (a.domain != "CURVE" or a.data_type != "FLOAT_VECTOR"):
            attrs.remove(a)
            a = None
        a = a or attrs.new(name, "FLOAT_VECTOR", "CURVE")
        a.data.foreach_set("vector", vals.ravel())
    hair[GUIDES] = guides_obj
    return len(hs)


def clear_weights(hair) -> bool:
    attrs = hair.data.attributes
    found = False
    for name in (IDS_ATTR, WEIGHTS_ATTR):
        a = attrs.get(name)
        if a is not None:
            attrs.remove(a)
            found = True
    return found


def relink(context, copies: dict) -> list[str]:
    """For tools that copy hair ({object: its copy}): a copy's guides are the copy of its guides, when that was made
    with it, and its guide weights are written again for those. Without them the weights go: they are for guides the
    copy isn't exported with. Returns notes."""
    context.view_layer.update()
    notes = []
    for hair, copy in copies.items():
        owner = copies.get(hair.get(GUIDES_FOR))
        if owner is not None:                       # a copy of guides, of hair that has a copy too
            copy[GUIDES_FOR] = owner
            if copy.parent == hair.get(GUIDES_FOR):
                attach.keep_world(copy, owner)
    for hair, copy in copies.items():
        guides = copies.get(linked_guides(hair))
        if guides is not None:
            copy[GUIDES] = guides
            if not has_weights(copy):
                continue
            try:
                write_weights(context, copy, guides)
                continue
            except Refused as exc:
                notes.append(str(exc))
        elif GUIDES in copy:
            del copy[GUIDES]
        if clear_weights(copy):
            notes.append(f"{copy.name} has no guide weights: they were for {hair.name}'s guides. Select those guides "
                         f"with the hair to copy both, or click Make Guides for {copy.name}")
    return notes


def make_guides(context, hair, settings, progress=None) -> tuple[object, int, int]:
    """Make (or remake) the guides of one hair object. Returns (guides object, guides, strands). Per cm² counts the
    real area the roots cover, from the scene's unit: not from the Scale the Groom Exporter gives the file."""
    with gexport.as_made([hair]):
        sizes, world, radius = read_strands(hair, context.evaluated_depsgraph_get())
    if not len(sizes):
        raise Refused(f"{hair.name} has no strands")
    if settings.mode == "TOTAL":
        count = core.guide_count(len(sizes), 0.0, total=settings.total)
    else:
        starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
        area_cm2 = core.root_area(world[starts]) * (100.0 * gexport.metres_per_unit()) ** 2
        count = core.guide_count(len(sizes), area_cm2, per_cm2=settings.per_cm2)
    g = core.make_guides(sizes, world, count, settings.points, progress=progress)
    obj = _store_guides(context, hair, g.sizes, g.positions, radius)
    return obj, len(g.sizes), len(sizes)


# --------------------------------------------------------------------------- export


def export_links(entries, depsgraph) -> dict:
    """For Export Groom: {hair object name: (groom_closest_guides, groom_guide_weights)} as float32 (C, 3) arrays,
    for the included hair that has guide weights. Raises ValueError when the file would be wrong in Unreal."""
    first, n = {}, 0
    for e in entries:                       # the groom_id each object's first strand gets, as export_grooms numbers
        if e.obj is not None and e.obj.type == "CURVES":
            first[e.obj.name] = n
            n += len(e.obj.evaluated_get(depsgraph).data.curves)
    listed = {e.obj.name: e for e in entries if e.obj is not None}
    links, without = {}, []
    for e in entries:
        if e.obj is None or e.obj.type != "CURVES" or e.guides:
            continue
        c = e.obj.evaluated_get(depsgraph).data
        count = len(c.curves)
        if not count:
            continue
        local = _read_vec(c.attributes, IDS_ATTR, count)
        weights = _read_vec(c.attributes, WEIGHTS_ATTR, count)
        if local is None or weights is None:
            without.append(e.obj.name)
            continue
        g = linked_guides(e.obj)
        ge = listed.get(g.name) if g is not None else None
        if ge is None or not ge.guides or ge.group_id != e.group_id:
            gname = g.name if g is not None else "its guides"
            raise ValueError(f"{e.obj.name} has guide weights for {gname}, but {gname} isn't exported as guides in "
                             f"group {e.group_id}. Tick it, mark it as guides and give it group ID {e.group_id}, "
                             f"or select {e.obj.name} and click Clear Weights under Physics Guides")
        ids = core.file_guide_ids(np.rint(local), first[g.name], len(g.evaluated_get(depsgraph).data.curves))
        if ids is None:
            raise ValueError(f"{g.name} changed since {e.obj.name}'s guide weights were written: select "
                             f"{e.obj.name} and click Write Weights again")
        links[e.obj.name] = (ids, weights.astype(np.float32))
    if links and without:
        raise ValueError(f"{', '.join(sorted(links))} {'has' if len(links) == 1 else 'have'} guide weights and "
                         f"{', '.join(without)} {'has' if len(without) == 1 else 'have'} none. Once any strand in a "
                         "file has them Unreal reads every strand with them, so the others would all follow one "
                         "guide. Write guide weights for them too, export them in another file, or clear the weights")
    return links


# --------------------------------------------------------------------------- operators


def _selected_hair(context, include_guides=False):
    sel = [o for o in context.selected_objects if o.type == "CURVES"]
    if not sel and context.active_object is not None and context.active_object.type == "CURVES":
        sel = [context.active_object]
    return [o for o in sel if include_guides or not is_guides(o, context)]


class MFB_OT_groom_make_guides(bpy.types.Operator):
    """Make the guide strands Unreal simulates from the selected hair: one smooth guide through the middle of each
    clump, in a Curves object of their own, listed as guides with the hair's group ID"""
    bl_idname = "mfb.groom_make_guides"
    bl_label = "Make Guides"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        gs = _settings(context)
        hairs = _selected_hair(context)
        skipped = [o.name for o in hairs if not gs.include_rare and core.rarely_simulated(o.name)]
        hairs = [o for o in hairs if o.name not in skipped]
        if not hairs:
            self.report({"ERROR"}, ("Only brows, lashes or fuzz are selected: turn on Brows, Lashes and Fuzz to make "
                                    "guides for them") if skipped else
                        "Select the hair Curves objects to make guides for (not their guides)")
            return {"CANCELLED"}
        wm = context.window_manager
        made, notes, weighted = [], [], 0
        t0 = time.time()
        wm.progress_begin(0, 100 * len(hairs))
        try:
            for i, hair in enumerate(hairs):
                def tick(f, i=i):
                    wm.progress_update(int(100 * (i + f)))
                try:
                    obj, n_guides, _ = make_guides(context, hair, gs, tick)
                except Refused as exc:                 # refused before anything changed
                    notes.append(str(exc))
                    continue
                made.append(f"{n_guides} for {hair.name}")
                if gs.write_weights:
                    try:
                        write_weights(context, hair, obj)
                        weighted += 1
                    except Refused as exc:
                        notes.append(str(exc))
                elif clear_weights(hair):              # they named the guides these replace
                    notes.append(f"Cleared {hair.name}'s old guide weights: they were for the guides these "
                                 "replace. Click Write Weights to write new ones")
        finally:
            wm.progress_end()
        if skipped:
            notes.append(f"Left out {', '.join(skipped)} (brows, lashes and fuzz: turn on Brows, Lashes and Fuzz "
                         "to include them)")
        if not made:
            self.report({"ERROR"}, "; ".join(notes))
            return {"CANCELLED"}
        msg = (f"Made guides: {', '.join(made)}{' with guide weights' if weighted else ''} "
               f"in {time.time() - t0:.1f} s")
        self.report({"WARNING"} if notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


class MFB_OT_groom_write_guide_weights(bpy.types.Operator):
    """Store the three nearest guides of each strand of the selected hair and their weights, for Unreal. The guides
    are the hair's own (from Make Guides), or the active object if it is a guides Curves object"""
    bl_idname = "mfb.groom_write_guide_weights"
    bl_label = "Write Guide Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        active = context.active_object
        picked = active if is_guides(active, context) else None
        hairs = [o for o in _selected_hair(context) if o is not picked]
        if not hairs:
            self.report({"ERROR"}, "Select the hair Curves objects to write guide weights for")
            return {"CANCELLED"}
        done, notes = [], []
        for hair in hairs:
            g = picked or linked_guides(hair)
            if g is None:
                notes.append(f"{hair.name} has no guides: click Make Guides, or select its guides last")
                continue
            try:
                n = write_weights(context, hair, g)
            except Refused as exc:
                notes.append(str(exc))
                continue
            done.append(f"{hair.name} ({n} strands, {g.name})")
        if not done:
            self.report({"ERROR"}, "; ".join(notes))
            return {"CANCELLED"}
        msg = f"Guide weights written for {', '.join(done)}"
        self.report({"WARNING"} if notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


class MFB_OT_groom_clear_guide_weights(bpy.types.Operator):
    """Remove the guide weights from the selected hair: Unreal then works out which guides move each strand itself"""
    bl_idname = "mfb.groom_clear_guide_weights"
    bl_label = "Clear Guide Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        cleared = [o.name for o in _selected_hair(context) if clear_weights(o)]
        if not cleared:
            self.report({"ERROR"}, "None of the selected hair has guide weights")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Cleared guide weights on {', '.join(cleared)}")
        return {"FINISHED"}


class MFB_PT_groom_guides(bpy.types.Panel):
    bl_label = "Physics Guides"
    bl_idname = "MFB_PT_groom_guides"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        gs = _settings(context)
        layout = self.layout
        layout.prop(gs, "mode", expand=True)
        layout.prop(gs, "per_cm2" if gs.mode == "DENSITY" else "total")
        layout.prop(gs, "points")
        layout.prop(gs, "include_rare")
        layout.prop(gs, "write_weights")
        layout.operator("mfb.groom_make_guides", icon="FORCE_CURVE")
        row = layout.row(align=True)
        row.operator("mfb.groom_write_guide_weights", text="Write Weights", icon="MOD_VERTEX_WEIGHT")
        row.operator("mfb.groom_clear_guide_weights", text="Clear Weights", icon="X")
        ob = context.active_object
        if ob is not None and ob.type == "CURVES":
            g = linked_guides(ob)
            if has_weights(ob):
                layout.label(text=f"Follows {g.name if g else 'missing guides'}", icon="CHECKMARK")
            elif ob.get(GUIDES_FOR) is not None:
                hair = ob.get(GUIDES_FOR)
                layout.label(text=f"Guides of {getattr(hair, 'name', '?')}: {len(ob.data.curves)}", icon="FORCE_CURVE")


CLASSES = (MFB_GroomGuideSettings, MFB_OT_groom_make_guides, MFB_OT_groom_write_guide_weights,
           MFB_OT_groom_clear_guide_weights, MFB_PT_groom_guides)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_groom_guides = PointerProperty(type=MFB_GroomGuideSettings)


def unregister():
    del bpy.types.Scene.mfb_groom_guides
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Layer Check and Push In (Character Assembler > Bind to Body): where the inner garments poke out through the garment
worn over them, and moving them back under it.

Select the inner garments, then the outer one last: the active object is the outer garment. Both are read as they
show (the rig's pose, shape keys such as Clothing Correctives, modifiers), at the current frame or at each frame of a
range, as the Penetration Report reads a garment and the skin (blender/penetration.py: the frame, every animated
value and the outer garment's Disable in Viewports are given back). Each inner vertex is measured against the outer
garment's surface (core/layers.py): how far it pokes out, or that the outer garment doesn't cover it there (past its
hem, its cuffs, its open front). The report goes to the status bar and is stored on the outer garment
(`mfb_layer_report`); optionally each inner garment gets a colour layer, MFB Layer Check, that Export to Unreal
leaves out.

Push In moves the inner garments' vertices that poke out back under the outer garment, by a gap, and the cloth
around with them: Push Out's maths and checks (blender/pushout.py), with the outer garment's surface turned inside
out in place of the skin. Its option, Move: Outer, moves the outer garment out over the inner ones instead: Push Out
with the inner garments' surface as the skin. What moves must be a garment Push Out supports (bound to the rig by
plain linear skinning, no shape keys...). Afterwards the layers are measured again, as Layer Check does, for the
report; then, at the frame shown, what moved and what it was measured against must show as they were measured, or
everything is given back.
"""
from __future__ import annotations

import traceback
from functools import cached_property

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import meshio as MIO
from ..core import layers as L
from ..core import pushout as U
from . import bind
from . import penetration as PB
from . import pushout as PO

TOOL = "Push In"


class Refused(PB.Refused):
    """Why Layer Check or Push In can't run; nothing is changed."""


class LayerSurface(PB.SkinSurface):
    """Garments as they show now, as a surface to measure another garment against (core/layers.Cover): `under`, the
    distance is positive under it (an outer garment), else over it (inner garments, for Move: Outer)."""

    def __init__(self, context, objects, frame=None, under: bool = True):
        super().__init__(context, objects, frame)
        self.under = under

    @cached_property
    def skin(self):
        return L.Cover(self.points, self.tris, L.WELD_MM / self.mm, self.under)


def _plural(n: int, one: str, many: str = "") -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _shells(objs) -> list[str]:
    """Why these garments can't be measured against: a Solidify on in the viewport gives them a second layer, facing
    in."""
    return [f"{o.name} has a Solidify modifier on in the viewport, which gives it a second layer facing in: turn it "
            "off in the viewport to check against the cloth itself" for o in objs
            if any(m.type == "SOLIDIFY" and m.show_viewport for m in o.modifiers)]


def layers(context) -> tuple:
    """(the outer garment, the inner garments, {name: why} of the selected meshes left out) from the selection: the
    active mesh is the outer garment, the other selected meshes with vertices the inner ones. Raises Refused."""
    active = context.active_object
    if active is None or active.type != "MESH" or active not in context.selected_objects:
        raise Refused("Select the inner garments, then the outer garment last, so that it is the active object")
    if bind._is_character_mesh(active):
        raise Refused(f"{active.name} is a mesh of the character, not a garment: to check against the skin, use the "
                      "Penetration Report")
    if not len(active.data.polygons):
        raise Refused(f"{active.name}, the outer garment, has no faces to check against")
    others = [o for o in PB._selected_meshes(context) if o != active and len(o.data.vertices)]
    left = {o.name: f"{o.name} is a mesh of the character, left alone" for o in others if bind._is_character_mesh(o)}
    inners = [o for o in others if not bind._is_character_mesh(o)]
    if not inners:
        raise Refused(f"Select the inner garments too, then {active.name} last (the outer garment)"
                      + (f": {'; '.join(left.values())}" if left else ""))
    out = [o.name for o in [active] + inners if context.view_layer.objects.get(o.name) != o]
    if out:
        raise Refused(f"{', '.join(out)} isn't in the view layer: include its collection (its checkbox in the "
                      "Outliner)")
    return active, inners, left


def measure(context, outer, inners, frames, crossing: bool, check: bool = True):
    """Measure the inner garments against the outer one, at each frame of `frames` (None: as the scene shows now).
    Returns (the tally, {name: (signed_mm, uncovered)} at the worst frame, {name: whether it showed its own vertices
    throughout}, the frame shown: a float). With `check`, refuses when the outer garment looks inside out, or worn
    under the inner one (core/layers.inside_out, at the first frame). Everything is given back."""
    kept = PB._Kept(context, [outer], frame_change=frames is not None)

    def seen(obj, fi, co, signed, uncovered, *_):
        if check and fi == 0:
            bad, out, n = L.inside_out(signed, uncovered)
            if bad:
                raise Refused(
                    f"{out} of the {n} vertices of {obj.name} that {outer.name} covers lie outside it: select the "
                    f"outer garment last, so that it is the active object, and check that {outer.name}'s faces face "
                    "out (Face Orientation overlay: blue outside; Mesh > Normals > Recalculate Outside). A garment "
                    "modelled with a lining or a thickness faces in on its inside: Layer Check needs one layer of "
                    "cloth")

    try:
        kept.enable_skin(context)
        tally, at_worst, own = PB.measure(
            context, kept, [outer], inners, frames, crossing, seen,
            lambda fi: LayerSurface(context, [outer], frames[fi] if frames else None))
    finally:
        kept.restore(context)
    return tally, at_worst, own, kept.frame[0] + kept.frame[1]


def _span(frames, now: float) -> str:
    return f"{frames[0]}-{frames[-1]}" if frames else f"{now:g}"


# ---------------------------------------------------------------- colours and the report

def _paint(obj, signed, uncovered, full_mm: float) -> None:
    me = obj.data
    _unpaint(obj)
    attr = me.color_attributes.new(L.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    MIO.set_colours(attr, L.ramp(signed, uncovered, full_mm))
    me[L.PROP_COLOURS], me[L.PROP_RED] = attr.name, float(full_mm)
    me.color_attributes.active_color = attr
    me.update()


def _unpaint(obj) -> None:
    me = obj.data
    if me.get(L.PROP_COLOURS) is None:
        return
    attr = L.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    for key in (L.PROP_COLOURS, L.PROP_RED):
        me.pop(key, None)
    me.update()


def _refresh(obj, signed, uncovered) -> None:
    """Refresh Layer Check's colour layer on a garment, if it carries one, in place and with its own Red At."""
    me = obj.data
    attr = L.owned_colours(me)
    if attr is not None and len(attr.data) == len(signed):
        MIO.set_colours(attr, L.ramp(signed, uncovered, me.get(L.PROP_RED, L.RED_MM)))
        me.update()


def _store(context, outer, report) -> None:
    """Write the report on the outer garment (None: take it off); what reads it follows."""
    if report is None:
        outer.pop(L.PROP_REPORT, None)
    else:
        outer[L.PROP_REPORT] = report
    outer.update_tag()
    context.view_layer.update()


def _verdict(report, outer: str, inners) -> tuple[str, bool]:
    """(the report's line for the status bar, whether anything pokes out)."""
    names = ", ".join(inners)
    if report["poking"]:
        msg = (f"{report['poking']} of {report['vertices']} vertices of {names} poke out through {outer} (frame "
               f"{report['frames']}); furthest {report['max_depth_mm']:.2f} mm, {report['worst_mesh']} vertex "
               f"{report['worst_vertex']} at frame {report['worst_frame']:g}")
    else:
        msg = f"Nothing pokes out through {outer} ({report['vertices']} vertices of {names}, frame {report['frames']})"
    if report["uncovered"]:
        msg += f"; {report['uncovered']} lie past its edges, where it doesn't cover them"
    return msg, bool(report["poking"])


def _bare(tally, own_names) -> list[str]:
    """Notes on the inner garments the outer one covers nowhere."""
    return [f"{name} isn't under it anywhere (every vertex lies past its edges)" for name in own_names
            if (r := tally.meshes.get(name)) is not None and r["ambiguous"].all()]


# ---------------------------------------------------------------- Layer Check

class MFB_OT_layer_check(bpy.types.Operator):
    """Find where the selected inner garments poke out through the outer garment (the active object), at the current
    frame or over a frame range: the vertices poking out, how far, and at which frame"""
    bl_idname = "mfb.layer_check"
    bl_label = "Layer Check"
    bl_options = {"REGISTER", "UNDO"}

    use_range: BoolProperty(name="Frame Range", default=False,
                            description="Check each frame of a range (the rig's action's, by default) instead of the "
                                        "current frame only")
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=1)
    frame_step: IntProperty(name="Step", default=1, min=1)
    crossing: BoolProperty(name="Count Crossing Faces", default=True,
                           description="Also count inner faces that cut through the outer garment with none of their "
                                       "vertices poking out")
    colours: BoolProperty(name="Colour the Inner Garments", default=True,
                          description="Show how far each vertex pokes out at the worst frame, in an MFB Layer Check "
                                      "colour attribute (Viewport Shading > Color > Attribute)")
    full_mm: FloatProperty(name="Red At (mm)", default=L.RED_MM, min=0.1, soft_max=50.0,
                           description="How far out is shown in red; yellow is just out")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = PB.rig_for(context, "", PB._selected_meshes(context))
        self.frame_start, self.frame_end = PB.default_range(context, arm)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        obj = context.active_object
        layout.label(text=f"Outer garment: {obj.name if obj is not None else 'none'}", icon="MOD_CLOTH")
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
        try:
            outer, inners, left = layers(context)
            notes = list(left.values())
            why = _shells([outer])
            if why:
                raise Refused(why[0])
            if self.use_range and self.frame_end < self.frame_start:
                raise Refused(f"End frame {self.frame_end} is before Start frame {self.frame_start}")
            frames = list(range(self.frame_start, self.frame_end + 1, self.frame_step)) if self.use_range else None
            tally, at_worst, own, now = measure(context, outer, inners, frames, self.crossing)
        except PB.Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        report = L.summary(outer.name, [o.name for o in inners], _span(frames, now), tally, self.crossing, now)
        _store(context, outer, report)
        for obj in inners:
            why = PB.write_refusal(obj)
            if why:
                if self.colours or obj.data.get(L.PROP_COLOURS) is not None:
                    notes.append(f"{why}: its colours aren't changed")
            elif self.colours and own[obj.name]:
                _paint(obj, *at_worst[obj.name], self.full_mm)
            else:
                _unpaint(obj)
                if self.colours:
                    notes.append(f"{obj.name}'s modifiers change its vertices (vertex numbers are those of the mesh "
                                 "as it shows): not coloured")
        msg, poke = _verdict(report, outer.name, [o.name for o in inners])
        notes += _bare(tally, [o.name for o in inners])
        if self.crossing and report["crossing_faces"]:
            notes.append(f"{_plural(report['crossing_faces'], 'inner face')} cross {outer.name} with no vertex "
                         "poking out")
        self.report({"WARNING"} if poke or notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


# ---------------------------------------------------------------- Push In

class _Saved:
    """What Push In gives back if it fails: the moved garments' vertex positions, the report on the outer garment,
    Layer Check's colour layers on the inner garments."""

    def __init__(self, outer, inners, garments):
        self.outer, self.garments = outer, list(garments)
        self.report = PB._plain(outer[L.PROP_REPORT]) if L.PROP_REPORT in outer else None
        self.colours = [(o.data, MIO.colours(attr)) for o in inners for attr in [L.owned_colours(o.data)]
                        if attr is not None]

    def restore(self, context) -> None:
        for g in self.garments:
            g.write(g.co)
        self.put_report(context)

    def put_report(self, context) -> None:
        for me, data in self.colours:
            MIO.set_colours(L.owned_colours(me), data)
            me.update()
        _store(context, self.outer, self.report)


class MFB_OT_layer_push_in(bpy.types.Operator):
    """Move the selected inner garments' vertices that poke out through the outer garment (the active object) back
    under it, by a gap, and the cloth around with them; or move the outer garment out over them"""
    bl_idname = "mfb.layer_push_in"
    bl_label = "Push In"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature the garments that move are bound to. "
                             "Choosing it sets the frame range to its action's", options={"SKIP_SAVE"},
                             update=PB._rig_changed)
    move: EnumProperty(name="Move", default="INNER", items=(
        ("INNER", "Inner Garments", "Move the inner garments' vertices that poke out back under the outer garment"),
        ("OUTER", "Outer Garment", "Move the outer garment out over the inner garments where they poke out")))
    use_range: BoolProperty(name="Frame Range", default=False,
                            description="Push each vertex at its deepest frame of a range (the rig's action's, by "
                                        "default) instead of at the current frame only")
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=1)
    frame_step: IntProperty(name="Step", default=1, min=1)
    gap_mm: FloatProperty(name="Gap (mm)", default=1.0, min=0.1, max=20.0, soft_max=5.0,
                          description="How far apart the two garments end where they cross, at least")
    falloff_mm: FloatProperty(name="Falloff (mm)", default=20.0, min=0.0, max=500.0, soft_max=100.0,
                              description="How far around the vertices that move the cloth moves with them, less and "
                                          "less (0: only those vertices move)")
    protect: StringProperty(name="Protect", default="",
                            description="A vertex group whose vertices (weight above 0) never move. Blank: none")
    faces: BoolProperty(name="Crossing Faces", default=False,
                        description="Also move the faces that cross the other garment with all their vertices on the "
                                    "right side of it, by moving their corners (and the cloth around with them)")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = PB.rig_for(context, self.armature, PB._selected_meshes(context))
        self.armature = arm.name if arm else ""
        self.frame_start, self.frame_end = PB.default_range(context, arm)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        obj = context.active_object
        layout.label(text=f"Outer garment: {obj.name if obj is not None else 'none'}", icon="MOD_CLOTH")
        layout.prop(self, "move")
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "use_range")
        col = layout.column(align=True)
        col.active = self.use_range
        col.prop(self, "frame_start")
        col.prop(self, "frame_end")
        col.prop(self, "frame_step")
        layout.prop(self, "gap_mm")
        layout.prop(self, "falloff_mm")
        layout.prop(self, "faces")
        layout.prop(self, "protect")

    def execute(self, context):
        try:
            outer, inners, chosen = layers(context)
            inner = self.move == "INNER"
            movers, covers = (inners, [outer]) if inner else ([outer], inners)
            why = _shells(covers)
            if why:
                raise Refused("; ".join(why))
            arm = PB.rig_for(context, self.armature, movers)
            if arm is None:
                raise Refused(f"{self.armature} is not a rig with an assembled body in this scene" if self.armature
                              else "Pick the character's rig: set Rig, or make it the only one in the scene")
            if self.use_range and self.frame_end < self.frame_start:
                raise Refused(f"End frame {self.frame_end} is before Start frame {self.frame_start}")
            if self.protect and not any(self.protect in o.vertex_groups for o in movers):
                raise Refused(f"{', '.join(o.name for o in movers)}: no {self.protect} vertex group to protect")
            frames = list(range(self.frame_start, self.frame_end + 1, self.frame_step)) if self.use_range else None
            measure(context, outer, inners, frames, False)                   # refuses an outer garment inside out
            rigs = PB._head_rigs(context, arm)
            arm_ev = arm.evaluated_get(context.evaluated_depsgraph_get())
            garments, left = [], dict(chosen)
            for o in movers:                                     # one that can't be moved doesn't stop the others
                try:
                    g = PO._Garment(o, self.protect, tool=TOOL)
                    g.check(arm, rigs[1:], frames is not None)
                    if g.bound:
                        g.bones(arm_ev)
                    garments.append(g)
                except PB.Refused as e:
                    left[o.name] = str(e)
            if not garments:
                raise Refused("; ".join(left.values()))
        except PB.Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        what = outer.name if inner else ", ".join(o.name for o in inners)
        against = PO.Against(tool=TOOL, what=what, report="the Layer Check report", writes=False,
                             surface=lambda c, objs, frame=None: LayerSurface(c, objs, frame, under=inner))
        saved = _Saved(outer, inners, garments)
        before = LayerSurface(context, covers, under=inner), PO._pose(context, rigs, covers)
        kept = PB._Kept(context, covers, frame_change=frames is not None)
        try:
            try:
                kept.enable_skin(context)
                garments, late, _, _, _ = PO.push_out(context, kept, arm, garments, frames, self.gap_mm,
                                                      self.falloff_mm, self.faces, against)
            finally:
                kept.restore(context)
            shown = [PB.evaluated(context, g.obj)[0] for g in garments]
            tally, at_worst, own, now = measure(context, outer, inners, frames, self.faces, check=False)
            report = L.summary(outer.name, [o.name for o in inners], _span(frames, now), tally, self.faces, now)
            for o in inners:
                if own[o.name]:
                    _refresh(o, *at_worst[o.name])
            _store(context, outer, report)
            for g, points in zip(garments, shown):
                g.must_show(context, points, report="the Layer Check report")
            if not before[0].same(LayerSurface(context, covers, under=inner)) or before[1] != PO._pose(context, rigs,
                                                                                                         covers):
                raise Refused(f"{what} or the rig doesn't show as it did before, once the garments are moved and the "
                              "Layer Check report is written: something on it depends on them")
            level, message, details = self._message(outer, inners, garments, report, tally,
                                                    {**left, **late})
        except PB.Refused as e:
            saved.restore(context)
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        except Exception as e:                                   # noqa: BLE001  (given back, then said)
            saved.restore(context)
            traceback.print_exc()
            self.report({"ERROR"}, f"{TOOL} failed ({type(e).__name__}: {e}). Nothing was changed")
            return {"CANCELLED"}
        for line in details:                                     # all in the Info log; the status bar shows the last
            self.report({"INFO"}, line)
        self.report(level, message)
        return {"FINISHED"}

    def _message(self, outer, inners, garments, report, tally, left):
        """(the level, the status bar's line, the details for the Info log). `report`: the layers once moved, as
        Layer Check measures them; `left`: {name: why} of the meshes left out."""
        inner = self.move == "INNER"
        n_before, n_seeds, moved, frozen = (sum(int(x(g).sum()) for g in garments) for x in (
            lambda g: g.under_before, lambda g: g.seed, lambda g: g.moved, lambda g: g.frozen & g.under_before))
        short = sum(int((g.status == U.SHORT).sum()) for g in garments)
        out = sum(int(np.isin(g.status, (U.CLEARED, U.SHORT)).sum()) for g in garments)
        largest = max(g.largest for g in garments)
        span = f"frame {report['frames']}"
        if report["poking"]:
            still = (f"{report['poking']} still poke{'s' if report['poking'] == 1 else ''} out, by up to "
                     f"{report['max_depth_mm']:.2f} mm")
        else:
            still = "none pokes out now"
        if not n_before:
            message = (f"Nothing pokes out through {outer.name} ({span}): nothing to push" if inner else
                       f"{outer.name} dips under none of the inner garments ({span}): nothing to move")
            if report["poking"]:
                message += f"; {still}"
        elif not n_seeds or not moved:
            message = f"Left in place: {_plural(n_seeds or n_before, 'vertex', 'vertices')} " + (
                "poking out" if inner else "dipping under the inner garments") + (
                ", protected or past the edge of the other garment" if not n_seeds else ", and no move brings them out")
            message += f"; {still}"
        elif inner:
            message = f"Pushed in {_plural(out, 'vertex', 'vertices')} poking out through {outer.name}, {still}"
        else:
            message = f"Moved {outer.name} out at {_plural(out, 'vertex', 'vertices')}; of the inner garments, {still}"
        warn = []
        for n, what in ((short, f"Short of the {self.gap_mm:g} mm gap"),
                        (frozen, "Left in place, past the edge of the other garment at some frame")):
            if n:
                warn.append(f"{what}: {_plural(n, 'vertex', 'vertices')}")
        if report["poking"]:
            warn.append(f"Still poking out through {outer.name}: {report['poking']}, the furthest "
                        f"{report['max_depth_mm']:.2f} mm ({report['worst_mesh']} vertex {report['worst_vertex']} at "
                        f"frame {report['worst_frame']:g})" + ("" if self.faces else
                                                               ": try Crossing Faces, or Move the other garment"))
        if self.faces and report.get("crossing_faces"):
            warn.append(f"{_plural(report['crossing_faces'], 'inner face')} still cross {outer.name} with no vertex "
                        "poking out: subdivide them and push again")
        if largest > U.WARN_MM:
            warn.append(f"A vertex moved {largest:.1f} mm: check the garments in other poses")
        bare = [g.name for g in garments if g.unprotected]
        if bare:
            warn.append(f"{', '.join(bare)}: no {self.protect} vertex group, nothing protected there")
        warn += left.values()
        if left:
            names = list(left)
            message += f". Left out: {', '.join(names[:2])}" + (f" and {len(names) - 2} more" if names[2:] else "")
        if warn:
            message += ". Details in the Info log"
        details = [f"{TOOL} ({span}): {_plural(n_before, 'vertex', 'vertices')} "
                   + ("poking out" if inner else "of the outer garment under the inner ones")
                   + f" before, {n_seeds} free to move; {moved} moved, the cloth around included, by up to "
                   f"{largest:.2f} mm"] if n_before else []
        return {"WARNING"} if warn else {"INFO"}, message, details + warn


CLASSES = (MFB_OT_layer_check, MFB_OT_layer_push_in)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

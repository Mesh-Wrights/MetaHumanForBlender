"""Ring Fit: slide a ring, or several, onto a finger of an assembled character, sized to it and weighted to its joint.

Bind to Body would give a ring the weights of the skin around it, so it bends and stretches with the knuckle. Here a
ring is weighted fully to one joint, the segment's (`ring_01_l` for the base of the left ring finger), and turns with
it without changing shape. The finger is measured on the body's LOD 0 skin at rest (its Basis and the rig's rest
pose), which no helper joint has moved; core/ring.py says how, and how the ring is read.

The ring's object is placed (its location, rotation and a uniform scale; the mesh isn't changed), parented to the rig
and given an Armature modifier, as Bind to Body does. It remembers the rig and the options (`PROP_RING`): Refit sizes
it again after the fingers change (Body Shape), with the rings fitted beside it; Refit to Character (refit.py) fits its
copy on another character's finger with them. Every ring is worked out before any is changed, so a refusal leaves them
all as they were.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, StringProperty
from mathutils import Matrix

from ..core import ring as R
from . import bind
from . import meshio as MIO
from .bind import PROP_GARMENT
from .penetration import mm_per_unit

# On a ring fitted with Fit Ring: {"rig": the armature, "side", "finger", "segment", "slide", "gap_mm", "turn" (degrees),
# "spacing_mm": the options used, "stack": the number shared by the rings fitted together, "order": its place in it,
# "joint": the joint it is weighted to}
PROP_RING = "mfb_ring"

FINGER_ITEMS = [(f.upper(), f.title(), f"The {f}" + ("" if f == "thumb" else " finger")) for f in R.FINGERS]
SEGMENT_ITEMS = [("BASE", "Base", "Between the knuckle at the hand and the next one (_01; the thumb's _02)"),
                 ("MIDDLE", "Middle", "Between the middle knuckles (_02); the thumb has none"),
                 ("TIP", "Tip", "From the last knuckle to the fingertip (_03)")]
SIDE_ITEMS = [("L", "Left", "The character's left hand"), ("R", "Right", "The character's right hand")]


class Refused(Exception):
    """Why the rings can't be fitted; nothing is changed."""


def _link(obj):
    """What Fit Ring recorded on `obj`, or None for a mesh that isn't a fitted ring."""
    link = obj.get(PROP_RING) if obj.type == "MESH" else None
    return link if hasattr(link, "keys") and "finger" in link.keys() else None


def rig_of(obj):
    """The rig a ring was fitted to, or None: it isn't a ring, or its rig was deleted."""
    link = _link(obj)
    arm = link.get("rig") if link is not None else None
    return arm if arm is not None and arm.type == "ARMATURE" and arm.users_scene else None


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def _segment(finger: str, part: str, side: str) -> R.Segment:
    try:
        return R.segment(finger.lower(), part, side.lower())
    except R.Unfit as e:
        raise Refused(str(e)) from None


class _Body:
    """A rig's LOD 0 body at rest, in world space: its skin and its joints' rest positions."""

    def __init__(self, arm):
        body = bind.character_mesh(arm, "body")
        if body is None:
            raise Refused(f"{arm.name} holds no body mesh: assemble the character with its body")
        try:
            self.inverse = arm.matrix_world.inverted()
        except ValueError:
            raise Refused(f"{arm.name} has a scale of zero: fix its transform first") from None
        self.arm, self.body = arm, body
        co = MIO.basis_positions(body.data, np.float64)
        m = np.array(body.matrix_world, np.float64)
        self.points = co @ m[:3, :3].T + m[:3, 3]
        self.tris = bind._triangles(body, co if body.data.shape_keys else None)
        if not len(self.tris):
            raise Refused(f"{body.name} has no faces to measure the fingers on")
        self.names = [b.name for b in arm.data.bones]
        mw = np.array(arm.matrix_world, np.float64)
        self.at = {b.name: mw[:3, :3] @ np.array(b.head_local, np.float64) + mw[:3, 3] for b in arm.data.bones}
        self.spans = {}

    def span(self, finger: str, part: str, side: str) -> R.Span:
        key = (finger, part, side)
        if key not in self.spans:
            self.spans[key] = self._span(finger, part, side)
        return self.spans[key]

    def _span(self, finger: str, part: str, side: str) -> R.Span:
        seg = _segment(finger, part, side)
        missing = [n for n in R.needed(finger.lower(), part, side.lower()) if n not in self.at]
        if missing:
            raise Refused(f"{self.arm.name} has no {', '.join(missing)} joint{'s' if len(missing) > 1 else ''}: Ring "
                          "Fit needs a MetaHuman body's hand")
        try:
            return R.finger_span(self.at, seg, side.lower(), self.points, self.tris)
        except R.Unfit as e:
            raise Refused(f"{e} (on {self.body.name})") from None


def _shape(obj) -> R.RingShape:
    co = MIO.basis_positions(obj.data, np.float64)
    shape = R.ring_shape(co, MIO.edges(obj.data), bind._triangles(obj, co if obj.data.shape_keys else None))
    if shape is None:
        raise Refused(f"{obj.name} has no hole to go on a finger: a ring is a loop around an opening")
    return shape


class Plan:
    """New placements for rings, worked out in memory. `write` changes the objects."""

    def __init__(self, context):
        self.context, self.bodies, self.rings, self.notes = context, {}, [], []
        self.mm = mm_per_unit(context)

    def add(self, arm, rings: list, side: str, finger: str, part: str, slide: float, gap_mm: float, turn: float,
            spacing_mm: float, stack: int) -> list:
        """Fit `rings` side by side on a finger of `arm`. Raises Refused. Returns what core.ring placed."""
        if arm not in self.bodies:
            self.bodies[arm] = _Body(arm)
        body = self.bodies[arm]
        for obj in rings:
            why = bind._refusal(obj, set(body.names))
            if why:
                raise Refused(why)
        shapes = [_shape(obj) for obj in rings]
        span = body.span(finger, part, side)
        try:
            placed = R.place(span, shapes, slide, gap_mm / self.mm, math.degrees(turn), spacing_mm / self.mm)
        except R.Unfit as e:
            raise Refused(f"{', '.join(o.name for o in rings)}: {e}") from None
        for order, (obj, p) in enumerate(zip(rings, placed)):
            link = {"rig": arm, "side": side, "finger": finger, "segment": part, "slide": slide, "gap_mm": gap_mm,
                    "turn": math.degrees(turn), "spacing_mm": spacing_mm, "stack": stack, "order": order,
                    "joint": p.joint}
            self.rings.append((obj, body, p, link))
            if p.over:
                self.notes.append(f"{obj.name} reaches over the knuckle at {p.over}: it can cut into the finger "
                                  "when it bends (narrow it, or slide it)")
        return placed

    def add_as_fitted(self, arm, rings: list, stack: int) -> list:
        """Fit `rings`, fitted together before, on the same finger of `arm` with the options the first of them was
        fitted with, as the stack `stack`. Raises Refused. Returns what core.ring placed."""
        link = _link(rings[0])
        return self.add(arm, rings, str(link.get("side", "L")), str(link.get("finger", "RING")),
                        str(link.get("segment", "BASE")), float(link.get("slide", 0.5)),
                        float(link.get("gap_mm", 0.3)), math.radians(float(link.get("turn", 0.0))),
                        float(link.get("spacing_mm", 0.5)), stack)

    def write(self, onto=None) -> None:
        """Place the rings, weight each to its joint, attach them to their rigs and record the links. `onto`: {a ring:
        the object placed in its stead}, its copy for another character (Refit to Character); the ring itself is
        then left as it is."""
        for obj, body, p, link in self.rings:
            obj = obj if onto is None else onto[obj]
            obj.matrix_world = Matrix(p.matrix.tolist())
            n = len(obj.data.vertices)
            bind._write_groups(obj, body.names, np.arange(n), np.full(n, body.names.index(p.joint)),
                               np.ones(n, np.float32))
            bind._attach(obj, body.arm, body.inverse).use_deform_preserve_volume = False
            if PROP_GARMENT in obj:                  # it follows its joint now, not a garment
                del obj[PROP_GARMENT]
            obj[PROP_RING] = link


def _next_stack(scene) -> int:
    return 1 + max((int(link.get("stack", 0)) for o in scene.objects if (link := _link(o)) is not None), default=0)


def _summary(placed, mm: float, gap_mm: float) -> str:
    """The rings' inside across, in mm (the finger's width there and twice the gap)."""
    inside = [2.0 * (p.fit.radius * mm + gap_mm) for p in placed]
    lo, hi = min(inside), max(inside)
    return f"{lo:.1f} mm inside" if hi - lo < 0.05 else f"{lo:.1f} to {hi:.1f} mm inside"


# ---------------------------------------------------------------- operators

class MFB_OT_fit_ring(bpy.types.Operator):
    """Slide the selected rings onto a finger of the character: sized to the finger there, and weighted fully to the
    segment's joint, so they turn with it and never stretch"""
    bl_idname = "mfb.fit_ring"
    bl_label = "Fit Ring"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body)",
                             options={"SKIP_SAVE"})
    side: EnumProperty(name="Hand", items=SIDE_ITEMS, default="L")
    finger: EnumProperty(name="Finger", items=FINGER_ITEMS, default="RING")
    segment: EnumProperty(name="Segment", items=SEGMENT_ITEMS, default="BASE")
    slide: FloatProperty(
        name="Slide", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
        description="Where along the segment the rings sit: 0 nearest the hand (where the finger leaves the palm, on "
                    "the base segment), 1 at the far knuckle")
    gap_mm: FloatProperty(name="Gap (mm)", default=0.3, min=0.0, max=5.0, step=10, precision=2,
                          description="Room between the finger and the ring's inside, all round")
    turn: FloatProperty(name="Turn", default=0.0, min=-math.pi, max=math.pi, subtype="ANGLE",
                        description="Turn the rings around the finger. 0: their top (a stone, a signet's face) faces "
                                    "the back of the hand")
    spacing_mm: FloatProperty(name="Spacing (mm)", default=0.5, min=0.0, max=10.0, step=10, precision=2,
                              description="Room between rings fitted side by side")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        link = _link(context.active_object) if context.active_object is not None else None
        if link is not None:                                 # start from the active ring's options
            for key in ("side", "finger", "segment"):
                try:
                    setattr(self, key, str(link.get(key)))
                except TypeError:
                    pass
            self.slide = float(link.get("slide", self.slide))
            self.gap_mm = float(link.get("gap_mm", self.gap_mm))
            self.turn = math.radians(float(link.get("turn", 0.0)))
            self.spacing_mm = float(link.get("spacing_mm", self.spacing_mm))
        if not self.armature:
            arm = bind._pick_rig(context, "") or (rig_of(context.active_object) if link is not None else None)
            if arm is None:
                rigs = bind.body_rigs(context.scene)
                parents = {o.parent for o in context.selected_objects if o.parent in rigs}
                arm = next(iter(parents)) if len(parents) == 1 else next(iter(rigs), None)
            self.armature = arm.name if arm else ""
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.row().prop(self, "side", expand=True)
        layout.prop(self, "finger")
        layout.prop(self, "segment")
        try:
            seg = R.segment(self.finger.lower(), self.segment, self.side.lower())
            layout.label(text=f"Weighted to {seg.joint}", icon="BONE_DATA")
        except R.Unfit as e:
            layout.label(text=str(e), icon="ERROR")
        layout.prop(self, "slide")
        layout.prop(self, "gap_mm")
        layout.prop(self, "turn")
        if sum(1 for o in context.selected_objects if o.type == "MESH") > 1:
            layout.prop(self, "spacing_mm")

    def execute(self, context):
        arm = bind._pick_rig(context, self.armature)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a rig with an assembled body in this scene"
                        if self.armature else "Pick the character's rig: select it too, or set Rig")
            return {"CANCELLED"}
        rings, skipped = bind._targets(context.selected_objects)
        if not rings:
            self.report({"ERROR"}, "Select the ring meshes to fit" + (f" ({'; '.join(skipped)})" if skipped else ""))
            return {"CANCELLED"}
        rings.sort(key=lambda o: o.name)                     # side by side in name order, the first nearest the hand
        plan = Plan(context)
        try:
            placed = plan.add(arm, rings, self.side, self.finger, self.segment, self.slide, self.gap_mm, self.turn,
                              self.spacing_mm, _next_stack(context.scene))
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        plan.write()
        joints = sorted({p.joint for p in placed})
        notes = skipped + plan.notes
        what = rings[0].name if len(rings) == 1 else _count(len(rings), "ring")
        msg = f"Fitted {what} on {', '.join(joints)} of {arm.name}, {_summary(placed, plan.mm, self.gap_mm)}"
        self.report({"WARNING"} if notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


def _stacks(context) -> tuple[list[list], list[str]]:
    """The fitted rings to refit, by the stack they were fitted in (in their order): the selected rings and the rings
    of the selected rigs, each with the rest of its stack. And why others were left out."""
    rigs = {o for o in context.selected_objects if o.type == "ARMATURE"}
    rings = [o for o in context.scene.objects if _link(o) is not None]
    chosen = {o for o in rings if o in context.selected_objects or _link(o).get("rig") in rigs}
    keys = {(_link(o).get("rig"), int(_link(o).get("stack", 0))) for o in chosen}
    notes, stacks = [], {}
    for o in rings:
        key = (_link(o).get("rig"), int(_link(o).get("stack", 0)))
        if key not in keys:
            continue
        if rig_of(o) is None:
            notes.append(f"{o.name}'s rig was deleted")
            continue
        stacks.setdefault(key, []).append(o)
    out = [sorted(s, key=lambda o: (int(_link(o).get("order", 0)), o.name)) for _, s in sorted(
        stacks.items(), key=lambda kv: (kv[0][0].name, kv[0][1]))]
    return out, notes


class MFB_OT_refit_rings(bpy.types.Operator):
    """Size the selected rings again, and the rings of the selected rigs, with the options each was fitted with
    (after Body Shape changes the fingers). Rings fitted together are refitted together"""
    bl_idname = "mfb.refit_rings"
    bl_label = "Refit Rings"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        stacks, notes = _stacks(context)
        if not stacks:
            self.report({"ERROR"}, "Select rings fitted with Fit Ring, or the rig they are on"
                        + (f" ({'; '.join(notes)})" if notes else ""))
            return {"CANCELLED"}
        plan = Plan(context)
        wm = context.window_manager
        wm.progress_begin(0, len(stacks))                    # a second or two per finger measured
        try:
            for i, rings in enumerate(stacks):
                wm.progress_update(i)
                plan.add_as_fitted(rig_of(rings[0]), rings, int(_link(rings[0]).get("stack", 0)))
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        plan.write()
        notes += plan.notes
        n = sum(len(s) for s in stacks)
        self.report({"WARNING"} if notes else {"INFO"},
                    f"Refitted {_count(n, 'ring')}" + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


class MFB_PT_rings(bpy.types.Panel):
    bl_label = "Ring Fit"
    bl_idname = "MFB_PT_rings"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Slides the selected rings onto a finger,")
        col.label(text="sized to it and weighted to its joint.")
        rigs = bind.body_rigs(context.scene)
        meshes = [o for o in context.selected_objects if o.type == "MESH" and not bind._is_character_mesh(o)]
        if not rigs:
            layout.label(text="Assemble a character with a body first", icon="INFO")
        elif not meshes:
            layout.label(text="Select the ring meshes", icon="INFO")
        row = layout.row(align=True)
        sub = row.row(align=True)
        sub.enabled = bool(rigs and meshes)
        sub.operator(MFB_OT_fit_ring.bl_idname, icon="MESH_TORUS")
        sub = row.row(align=True)
        sub.enabled = any(_link(o) is not None or o in rigs for o in context.selected_objects)
        sub.operator(MFB_OT_refit_rings.bl_idname, text="Refit", icon="FILE_REFRESH")
        active = context.active_object
        link = _link(active) if active is not None else None
        if link is not None:
            arm = rig_of(active)
            layout.label(text=f"{active.name}: on {link.get('joint', '?')} of {arm.name}" if arm
                         else f"{active.name}: rig deleted", icon="LINKED" if arm else "UNLINKED")


CLASSES = (MFB_OT_fit_ring, MFB_OT_refit_rings, MFB_PT_rings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

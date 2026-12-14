"""Bind to Garment: skin small pieces (buttons, pockets, buckles, belts) with the weights of the garment they sit on.

Bind to Body (bind.py) weights a button from the skin under it. Once the cloth's own weights are painted, the two
disagree and the button floats off the cloth, or sinks into it. Here each piece takes the weights of the garment's
surface: at the nearest point to each vertex, or (Same Weights per Part) at the nearest point to the middle of each
separate part, which then no longer bends with the cloth. The piece is attached to the garment's rig with plain
linear skinning, as the garment must be, and remembers the garment and the options (`bind.PROP_GARMENT`). Update
copies the weights again from there.

A piece can be the garment of another one (a buckle on a belt): Update then works from the garment outwards, each
piece reading the new weights of the one before. Everything is worked out in memory first (`Plan`), so a refusal
leaves every mesh as it was.

Where a mesh stands is read from the view layer. One that it doesn't evaluate (an excluded collection, Disable in
Viewports) has its last placement, or none once the file is opened again: such a piece is left alone, such a garment
refused.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, IntProperty

from ..core import bind as B
from . import bind
from .bind import PROP_GARMENT
from .export_ue import is_character_rig
from .fit_report import not_shown


class Refused(Exception):
    """Why the pieces can't be bound; nothing is changed."""


# ---------------------------------------------------------------- the link

def _link(obj):
    """What Bind to Garment recorded on `obj`, or None for a mesh that isn't a piece."""
    link = obj.get(PROP_GARMENT) if obj.type == "MESH" else None
    return link if hasattr(link, "keys") and "garment" in link.keys() else None


def garment_of(obj, known=()):
    """The garment `obj` follows, or None: it isn't a piece, or its garment was deleted. The link is a user of the
    garment, so one deleted in the interface stays in the file, in no scene. `known`: garments known to be in one
    (looking it up reads every object of the file)."""
    link = _link(obj)
    garment = link["garment"] if link is not None else None
    return garment if garment is not None and (garment in known or garment.users_scene) else None


def _leads(obj) -> list:
    """`obj`, the garment it follows, the one that garment follows, and so on. Raises Refused on a loop."""
    leads = [obj]
    while (above := garment_of(leads[-1])) is not None:
        if above in leads:
            names = ", ".join(sorted(o.name for o in leads[leads.index(above):]))
            raise Refused(f"{names} follow each other in a loop: bind one of them to another garment or to the body")
        leads.append(above)
    return leads


def _followers(scene) -> dict:
    """{garment: the pieces of `scene` that follow it}."""
    out = {}
    for o in scene.objects:
        garment = garment_of(o, out)
        if garment is not None:
            out.setdefault(garment, []).append(o)
    return out


# ---------------------------------------------------------------- the weights

def _weight_modifiers(obj, armature, bone_names) -> list[str]:
    """The active modifiers of `obj` ahead of its Armature modifier (`armature`, None for one to be added first) that
    change the weights it reads: the ones in the mesh aren't the ones that deform it then."""
    out = []
    for m in obj.modifiers if armature is not None else ():
        if m == armature:
            break
        if not (m.show_viewport or m.show_render):
            continue
        if m.type == "DATA_TRANSFER":
            changes = m.use_vert_data and "VGROUP_WEIGHTS" in m.data_types_verts
        else:
            changes = (m.type == "VERTEX_WEIGHT_MIX" and m.vertex_group_a in bone_names
                       or m.type in ("VERTEX_WEIGHT_EDIT", "VERTEX_WEIGHT_PROXIMITY") and m.vertex_group in bone_names)
        if changes:
            out.append(m.name)
    return out


def _check_weight_modifiers(obj, armature, bone_names) -> None:
    names = _weight_modifiers(obj, armature, bone_names)
    if names:
        raise Refused(f"{obj.name} has modifiers that change its weights ({', '.join(names)}): apply or remove them")


def _rig_of(garment):
    """The character's rig that deforms `garment`. Raises Refused when there is none, or when a piece with the same
    weights wouldn't deform as the garment does."""
    if bind._is_character_mesh(garment):
        raise Refused(f"{garment.name} is a mesh of a character: use Bind to Body to copy the body's weights")
    active = bind._active_armatures(garment)
    if not active:
        raise Refused(f"{garment.name} isn't bound to a character's rig: run Bind to Body on it first")
    why = bind._unfit(garment)
    if why:
        raise Refused(why)
    m = active[0]
    if not is_character_rig(m.object) or not m.object.users_scene:
        raise Refused(f"{garment.name}'s Armature modifier deforms it by "
                      f"{m.object.name if m.object else 'no object'}, not by a character's rig: run Bind to Body on "
                      "it first")
    if not (m.show_viewport and m.show_render):
        where = "renders" if m.show_viewport else "the viewport"
        raise Refused(f"{garment.name}'s Armature modifier is off in {where}: turn it on there too, as it will be on "
                      "the pieces")
    if garment.parent is not None and garment.parent_type != "OBJECT":
        raise Refused(f"{garment.name} is parented to {garment.parent.name} by {garment.parent_type.title()}, on top "
                      "of its Armature modifier: parent it to the rig as an object")
    uses = [label for on, label in ((m.use_deform_preserve_volume, "Preserve Volume"),
                                    (m.use_bone_envelopes, "Bone Envelopes"),
                                    (not m.use_vertex_groups, "Vertex Groups off"),
                                    (m.use_multi_modifier, "Multi Modifier"),
                                    (bool(m.vertex_group), f"the vertex group {m.vertex_group} as a mask")) if on]
    if uses:
        raise Refused(f"{garment.name}'s Armature modifier uses {', '.join(uses)}: pieces follow plain linear "
                      "skinning by vertex groups only")
    _check_weight_modifiers(garment, m, m.object.data.bones)
    return m.object


class _Garment:
    """A garment as pieces read it: its surface where its shape keys put it, and at each vertex the weights its
    Armature modifier applies (deforming bones only, scaled to sum to 1). `planned`: the (rig, rows, joints, weights)
    it is about to get, for a piece that others follow."""

    def __init__(self, context, obj, planned=None):
        why = not_shown(context, obj)
        if why:
            raise Refused(why)
        self.obj = obj
        self.arm = planned[0] if planned else _rig_of(obj)
        if not len(obj.data.polygons):
            raise Refused(f"{obj.name} has no faces for a piece to sit on")
        try:
            self.arm_inverse = self.arm.matrix_world.inverted()
        except ValueError:
            raise Refused(f"{self.arm.name} has a scale of zero: fix its transform first") from None
        bones = self.arm.data.bones
        self.names = [b.name for b in bones]
        held = [B.dense(*planned[1:], len(obj.data.vertices))] if planned else None
        surface = bind.Surface([obj], {b.name: i for i, b in enumerate(bones) if b.use_deform}, shaped=True, held=held)
        surface.weights = B.normalized(surface.weights)
        self.surface = surface
        self.weighted = surface.weights.any(axis=1)
        self.limit = bind.dna_influences(bind.character_mesh(self.arm, "body") or bind.character_mesh(self.arm, "head"))

    def weigh(self, piece, same_per_part: bool, influences: int) -> tuple:
        """(rows, joints, weights) for each vertex of `piece`. Raises Refused when the garment has no weight where
        the piece needs one."""
        points = bind._world_points(piece, shaped=True)
        part = None
        if same_per_part:
            edges = np.empty(len(piece.data.edges) * 2, np.int64)
            piece.data.edges.foreach_get("vertices", edges)
            part = B.parts(bind._shaped_points(piece), edges)
        corners, bary = self.surface.corners_at(points if part is None else B.middles(points, part))
        needs = B.needed(bary, *(self.surface.points[corners[:, i]] for i in range(3)), self.surface.rounding)
        bare = np.unique(corners[needs & ~self.weighted[corners]])
        if len(bare):
            raise Refused(f"{self.obj.name} has no weight on the rig's bones at {len(bare)} of the vertices under "
                          f"{piece.name} (vertex {', '.join(map(str, bare[:3]))}{'...' if len(bare) > 3 else ''}): "
                          "weight-paint them first")
        rows, joints, weights = B.interpolate(corners, bary, self.surface.joints, self.surface.weights,
                                              len(self.names))
        rows, joints, weights = B.limit(rows, joints, weights, influences or self.limit)
        if part is not None:
            rows, joints, weights = B.spread(rows, joints, weights, part)
        return rows, joints, weights.astype(np.float32)      # as the mesh stores them


class Plan:
    """New weights for pieces, worked out in memory. `write` changes the meshes."""

    def __init__(self, context):
        self.context, self.garments, self.pieces = context, {}, []

    def add(self, piece, garment, same_per_part: bool, influences: int) -> None:
        """Weigh `piece` on `garment`: on its new weights when it was added before. Raises Refused."""
        if garment not in self.garments:
            self.garments[garment] = _Garment(self.context, garment)
        on = self.garments[garment]
        why = not_shown(self.context, piece) or bind._refusal(piece, set(on.names))
        if why:
            raise Refused(why)
        _check_weight_modifiers(piece, bind._own_armature(piece, on.arm), set(on.names))
        entries = on.weigh(piece, same_per_part, influences)
        self.pieces.append((piece, on, entries, {"garment": garment, "same_per_part": same_per_part,
                                                 "influences": influences}))

    def expect(self, piece) -> None:
        """Others follow `piece`, added last: they read its new weights."""
        _, on, entries, _ = self.pieces[-1]
        self.garments[piece] = _Garment(self.context, piece, (on.arm, *entries))

    def write(self) -> int:
        """Give the pieces their weights, attach them and record the links. Returns the number of vertices."""
        for piece, on, (rows, joints, weights), link in self.pieces:
            bind._write_groups(piece, on.names, rows, joints, weights)
            bind._attach(piece, on.arm, on.arm_inverse).use_deform_preserve_volume = False
            piece[PROP_GARMENT] = link
        return sum(len(piece.data.vertices) for piece, *_ in self.pieces)


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- operators

class MFB_OT_bind_to_garment(bpy.types.Operator):
    """Skin the selected pieces (buttons, pockets, belts) to the rig with the weights of the active garment, so that
    they follow the cloth they sit on. Select the garment last"""
    bl_idname = "mfb.bind_to_garment"
    bl_label = "Bind to Garment"
    bl_options = {"REGISTER", "UNDO"}

    same_per_part: BoolProperty(
        name="Same Weights per Part", default=True,
        description="For buttons and buckles: each separate part of a piece takes the weights of one point, the "
                    "garment's nearest to its middle, and no longer bends with the cloth. Turn it off for soft pieces "
                    "(pockets, patches, belts): each vertex takes the weights of the garment's nearest point")
    max_influences: IntProperty(
        name="Influences per Vertex", default=0, min=0, max=32,
        description="Joints kept per vertex, the largest weights first. 0: the body DNA's limit "
                    f"({bind.DEFAULT_INFLUENCES} when it gives none)")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        if context.active_object is not None:
            layout.label(text=f"Garment: {context.active_object.name}", icon="MATCLOTH")
        layout.use_property_split = True
        layout.prop(self, "same_per_part")
        layout.prop(self, "max_influences")

    def execute(self, context):
        garment = context.active_object
        if garment is None or garment.type != "MESH" or garment not in context.selected_objects:
            self.report({"ERROR"}, "Select the pieces, then the garment they sit on last (the active object)")
            return {"CANCELLED"}
        pieces, notes = bind._targets(o for o in context.selected_objects if o != garment)
        if not pieces:
            self.report({"ERROR"}, f"Select the pieces to bind to {garment.name}"
                        + (f" ({'; '.join(notes)})" if notes else ""))
            return {"CANCELLED"}
        plan = Plan(context)
        try:
            leads = _leads(garment)
            for piece in pieces:
                if piece in leads:
                    raise Refused(f"{garment.name} follows {piece.name}: {piece.name} can't follow it too. Bind one "
                                  "of them to another garment or to the body")
            for piece in pieces:
                plan.add(piece, garment, self.same_per_part, self.max_influences)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        count = plan.write()
        self.report({"WARNING"} if notes else {"INFO"},
                    "; ".join([f"Bound {_count(len(pieces), 'piece')} ({count} vertices) to {garment.name}"] + notes))
        return {"FINISHED"}


class MFB_OT_update_pieces(bpy.types.Operator):
    """Copy the garment's weights again to the selected pieces, and to every piece of the selected garments, with the
    options each was bound with"""
    bl_idname = "mfb.update_pieces"
    bl_label = "Update Pieces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        followers = _followers(context.scene)
        chosen = [o for o in context.selected_objects if _link(o) is not None]
        todo = [o for o in context.selected_objects if o.type == "MESH"]
        while todo:                                          # outwards: the pieces of the selected, then theirs
            for piece in followers.get(todo.pop(), ()):
                if piece not in chosen:
                    chosen.append(piece)
                    todo.append(piece)
        if not chosen:
            self.report({"ERROR"}, "Select pieces bound with Bind to Garment, or the garment they follow")
            return {"CANCELLED"}
        pieces, notes = bind._targets(chosen)
        notes += [f"{o.name}'s garment was deleted" for o in pieces if garment_of(o) is None]
        pieces = [o for o in pieces if garment_of(o) is not None]
        away = {o: why for o in pieces if (why := not_shown(context, o))}
        notes += away.values()
        pieces = [o for o in pieces if o not in away]
        if not pieces:
            self.report({"ERROR"}, f"Nothing to update: {'; '.join(notes)}")
            return {"CANCELLED"}
        plan = Plan(context)
        try:
            depth = {piece: len(_leads(piece)) for piece in pieces}
            for piece in sorted(pieces, key=lambda o: (depth[o], o.name)):       # each after the garment it follows
                link = _link(piece)
                plan.add(piece, garment_of(piece), bool(link.get("same_per_part", True)),
                         int(link.get("influences", 0)))
                if any(other in pieces for other in followers.get(piece, ())):
                    plan.expect(piece)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        count = plan.write()
        on = sorted({garment_of(piece).name for piece in pieces})
        self.report({"WARNING"} if notes else {"INFO"},
                    "; ".join([f"Updated {_count(len(pieces), 'piece')} ({count} vertices) on {', '.join(on)}"]
                              + notes))
        return {"FINISHED"}


def draw_panel(layout, context) -> None:
    """Bind to Garment and Update, in the Bind to Body panel."""
    active = context.active_object
    selected = [o for o in context.selected_objects if o.type == "MESH"]
    followers = _followers(context.scene)
    row = layout.row(align=True)
    sub = row.row(align=True)
    sub.enabled = len(selected) > 1 and active in selected
    sub.operator(MFB_OT_bind_to_garment.bl_idname, icon="MATCLOTH")
    sub = row.row(align=True)
    sub.enabled = any(o in followers or _link(o) is not None for o in selected)
    sub.operator(MFB_OT_update_pieces.bl_idname, text="Update", icon="FILE_REFRESH")
    if active in selected and _link(active) is not None:
        garment = garment_of(active)
        layout.label(text=f"{active.name} follows {garment.name}" if garment else f"{active.name}: garment deleted",
                     icon="LINKED" if garment else "UNLINKED")


CLASSES = (MFB_OT_bind_to_garment, MFB_OT_update_pieces)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

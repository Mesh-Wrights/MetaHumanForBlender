"""Hand Contact Check (Character Assembler > Bind to Body): where the character's fingers go into its face, its body,
its other hand or the selected props, how deep, and at which frame. It only reports: fixing a contact means changing
the animation, which is up to the animator.

The hands are the LOD 0 body's vertices that its hand and finger joints weight most (core.hand_contact). Each hand is
measured, as the scene shows it (the depsgraph: pose, shape keys, modifiers), against the character's skin (its LOD 0
body and head, hidden or not, as the Penetration Report finds them) without the forearm it belongs to, and against
each prop, at the current frame or at each frame of a range. The contacts are stored on the armature
(`mfb_hand_contacts`) and listed in the Hand Contact Check panel: a click goes to the contact's deepest frame and
colours its vertices on the body (`MFB Hand Contact`, left out of Export to Unreal). The frame, the animated values and
the skin's Disable in Viewports are given back after the check, as the Penetration Report gives them back.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import bind
from . import meshio as MIO
from . import penetration as PB
from . import rig
from ..core import hand_contact as H
from ..core import penetration as P

PROP_REPORT = H.PROP_REPORT
ROWS = 20                   # the contacts the panel lists, the deepest first


class Refused(PB.Refused):
    """Why the check can't be made; nothing is changed."""


# ---------------------------------------------------------------- the character

def rig_for(context, name: str = ""):
    """The rig named `name`; else the active rig or the scene's only one; else the rig whose mesh is active."""
    arm = bind._pick_rig(context, name)
    if arm is not None or name:
        return arm
    obj = context.active_object
    rigs = bind.body_rigs(context.scene)
    if obj is not None and obj.parent in rigs:
        return obj.parent
    return None


def hands_of(arm, body) -> H.Hands:
    """The hands on the body, from the rig's joints and the body's vertex groups. Raises Refused."""
    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    index = {n: j for j, n in enumerate(names)}
    parents = [index[b.parent.name] if b.parent else j for j, b in enumerate(bones)]
    joints, weights = bind._source_weights(body, index)         # from its vertex groups named after a joint
    hands = H.Hands.from_weights(names, parents, H.most_weighted(joints, weights))
    if hands is None:
        raise Refused(f"{arm.name} has no lowerarm_l and hand_l, or lowerarm_r and hand_r joints: the hands are found "
                      "from a MetaHuman body's arm and hand joints")
    missing = [H.SIDES[s] for s in (0, 1) if not len(hands.vertices(s))]
    if len(missing) == 2:
        raise Refused(f"{body.name} has no vertices weighted to the hand joints: the hands are found from its skin "
                      "weights. Assemble the character again")
    return hands


def _is_working_copy(obj) -> bool:
    """A copy of the character or its clothes that a tool made to sculpt or export: it lies on the hands, and is no
    prop."""
    from . import clothing_correctives, game_lod, hand_correctives_ui, hand_detail, wrinkle_baker
    return any(p in obj for p in (hand_detail.PROP_SCULPT, clothing_correctives.PROP_COPY, game_lod.SCULPT,
                                  hand_correctives_ui.PROP_SCULPT_RIG, wrinkle_baker.PROP_SCULPT, rig.PROP_ARKIT))


def props_of(context, arm, skins) -> list:
    """The selected meshes that aren't the character's, nor the copies its tools work on: the props."""
    return [o for o in context.selected_objects if o.type == "MESH" and o not in skins and len(o.data.vertices)
            and not bind._is_character_mesh(o) and not _is_working_copy(o)]


# ---------------------------------------------------------------- measuring

class _Surface:
    """A mesh (or the skin) as it shows now: core's Skin and the BVH tree of the triangles `kept` of it."""

    def __init__(self, points, tris, groups, mm: float):
        self.points = np.asarray(points, np.float64)
        self.tris = np.asarray(tris, np.int64).reshape(-1, 3)
        self.skin = P.Skin(self.points, self.tris, groups, P.WELD_MM / mm)
        self.listed = self.points.tolist()
        self.mm = mm

    def nearest(self, points, kept=None) -> tuple[np.ndarray, np.ndarray]:
        """(nearest points (N, 3), their triangles (N,) as indices of `kept`, or of every triangle)."""
        tris = self.tris if kept is None else self.tris[kept]
        tree = BVHTree.FromPolygons(self.listed, tris.tolist(), all_triangles=True)
        n = len(points)
        q, ti = np.zeros((n, 3)), np.zeros(n, np.int64)
        for i, p in enumerate(np.asarray(points, np.float64)):
            loc, _, idx, _ = tree.find_nearest(Vector(p))
            if loc is None:                         # an empty tree: never nearer than anything
                ti[i] = -1
                continue
            q[i], ti[i] = loc, idx
        return q, ti


def measure_frame(context, body, head, hands: H.Hands, props, wanted, min_depth: float, mm: float):
    """(hits, ambiguous) at the frame the scene shows: the hits of both hands (core.hand_contact.hits), and per side
    the set of its vertices as deep as a hit that lie nearest an open edge. Those nearest the cut where the hand's
    own forearm was left out are neither: that is the hand's own arm. Raises Refused."""
    co_b, tris_b, _ = PB.evaluated(context, body)
    if len(co_b) != len(hands.arm):
        raise Refused(f"{body.name}'s modifiers change its vertices: the hands are found by its vertex numbers. Turn "
                      "off those that aren't deformers in the viewport")
    points, tris, groups, head_tri = [co_b], [tris_b], [np.zeros(len(co_b), np.int64)], [np.zeros(len(tris_b), bool)]
    if head is not None:
        co_h, tris_h, _ = PB.evaluated(context, head)
        points.append(co_h)
        tris.append(tris_h + len(co_b))
        groups.append(np.ones(len(co_h), np.int64))
        head_tri.append(np.ones(len(tris_h), bool))
    n_other = sum(len(p) for p in points[1:])
    arm = np.concatenate([hands.arm, np.full(n_other, -1, np.int64)])
    part = np.concatenate([hands.part, np.full(n_other, -1, np.int64)])
    head_tri = np.concatenate(head_tri)
    character = None
    if wanted & {H.FACE, H.BODY, H.OTHER_HAND}:
        character = _Surface(np.concatenate(points), np.concatenate(tris), np.concatenate(groups), mm)
    surfaces = []
    for obj in props if H.PROP in wanted else ():
        co, t, _ = PB.evaluated(context, obj)
        if len(t):
            surfaces.append((obj.name, _Surface(co, t, np.zeros(len(co), np.int64), mm)))
    found, unsure = [], {0: set(), 1: set()}
    for side in (0, 1):
        verts = hands.vertices(side)
        if not len(verts):
            continue
        at, of = co_b[verts], hands.part[verts]
        if character is not None:
            kept, kinds, cut = H.surface_for(side, character.tris, arm, part, head_tri)
            if len(kept):
                q, ti = character.nearest(at, kept)
                tri = kept[ti]
                signed, amb = character.skin.classify(at, q, tri, mm)
                on_cut = H.on_cut(character.points, character.tris[tri], q, cut)    # by its own forearm: not a
                got, deep_amb = H.hits(side, verts, of, signed, amb | on_cut, kinds[ti], "", min_depth,  # contact
                                       wanted - {H.PROP})
                found += got
                unsure[side].update(int(v) for v in verts[deep_amb & ~on_cut])
        for name, s in surfaces:
            q, ti = s.nearest(at)
            signed, amb = s.skin.classify(at, q, ti, mm)
            got, deep_amb = H.hits(side, verts, of, signed, amb, H.KINDS.index(H.PROP), name, min_depth, (H.PROP,))
            found += got
            unsure[side].update(int(v) for v in verts[deep_amb])
    return found, unsure


def check(context, kept, body, head, hands, props, wanted, frames, min_depth: float):
    """(contacts, unsure: the hand vertices that seemed to go in but lie nearest an open edge, at any frame) over
    `frames` (None: as the scene shows now). The caller gives the frame back (`kept`). Raises Refused."""
    mm = PB.mm_per_unit(context)
    contacts, unsure = H.Contacts(), set()
    now = context.scene.frame_current + context.scene.frame_subframe
    wm = context.window_manager
    wm.progress_begin(0, len(frames or [None]))
    try:
        for i, f in enumerate(frames or [None]):
            if f is not None:
                context.scene.frame_set(f)
                kept.enable_skin(context)
            found, amb = measure_frame(context, body, head, hands, props, wanted, min_depth, mm)
            contacts.add(i, now if f is None else f, found)
            unsure |= {(s, v) for s, vs in amb.items() for v in vs}
            wm.progress_update(i + 1)
    finally:
        wm.progress_end()
    return contacts.result(), unsure


# ---------------------------------------------------------------- the report and the colours

def stored(arm) -> dict | None:
    """The last check stored on the armature, as plain values, or None."""
    r = arm.get(PROP_REPORT) if arm is not None else None
    if r is None or not hasattr(r, "to_dict"):
        return None
    return r.to_dict()


def stored_contacts(arm) -> list[H.Contact]:
    r = stored(arm)
    try:
        return [H.Contact.from_record(c) for c in (r or {}).get("contacts", [])]
    except (KeyError, TypeError, ValueError):
        return []


def write_refusal(obj) -> str:
    """Why the body can't be coloured (empty if it can)."""
    if obj.data.library or obj.library:
        return f"{obj.name} is linked from another file"
    if sum(1 for o in bpy.data.objects if o.data == obj.data) > 1:
        return f"{obj.name} shares its mesh with other objects"
    return ""


def unpaint(obj) -> bool:
    """Remove the colour layer the check made on a mesh, and its record; True if there was one."""
    me = obj.data
    if me.get(H.PROP_COLOURS) is None:
        return False
    attr = H.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    me.pop(H.PROP_COLOURS, None)
    me.update()
    return True


def paint(obj, contact: H.Contact) -> None:
    me = obj.data
    unpaint(obj)
    attr = me.color_attributes.new(H.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    MIO.set_colours(attr, H.colours(len(me.vertices), contact.vertices, contact.depths))
    me[H.PROP_COLOURS] = attr.name
    me.color_attributes.active_color = attr
    me.update()


# ---------------------------------------------------------------- operators

def _rig_changed(self, context):
    arm = context.scene.objects.get(self.armature)
    if arm is not None and arm.type == "ARMATURE":
        self.frame_start, self.frame_end = PB.default_range(context, arm)


class MFB_OT_hand_contact_check(bpy.types.Operator):
    """Find where the character's fingers go into its face, its body, its other hand or the selected props, at the
    current frame or over a frame range: the finger, what it goes into, how deep and at which frame. Only reports"""
    bl_idname = "mfb.hand_contact_check"
    bl_label = "Hand Contact Check"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body). "
                             "Choosing it sets the frame range to its action's", options={"SKIP_SAVE"},
                             update=_rig_changed)
    face: BoolProperty(name="Face", default=True, description="Check the hands against the head mesh")
    body: BoolProperty(name="Body", default=True,
                       description="Check the hands against the body, without the forearm each hand belongs to")
    other_hand: BoolProperty(name="Other Hand", default=True, description="Check each hand against the other one")
    props: BoolProperty(name="Props", default=True,
                        description="Check the hands against the selected meshes that aren't the character's")
    use_range: BoolProperty(name="Frame Range", default=False,
                            description="Check each frame of a range (the rig's action's, by default) instead of "
                                        "the current frame only")
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=1)
    frame_step: IntProperty(name="Step", default=1, min=1)
    min_depth: FloatProperty(name="Min Depth (mm)", default=H.MIN_DEPTH_MM, min=0.0, soft_max=10.0,
                             description="Count a contact from this depth: less is resting on the skin")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = rig_for(context, self.armature)
        self.armature = arm.name if arm else ""                 # sets the range (_rig_changed)
        self.frame_start, self.frame_end = PB.default_range(context, arm)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        col = layout.column(heading="Against", align=True)
        col.prop(self, "face")
        col.prop(self, "body")
        col.prop(self, "other_hand")
        col.prop(self, "props")
        layout.prop(self, "use_range")
        col = layout.column(align=True)
        col.active = self.use_range
        col.prop(self, "frame_start")
        col.prop(self, "frame_end")
        col.prop(self, "frame_step")
        layout.prop(self, "min_depth")

    def wanted(self) -> set:
        return {k for k, on in ((H.FACE, self.face), (H.BODY, self.body), (H.OTHER_HAND, self.other_hand),
                                (H.PROP, self.props)) if on}

    def execute(self, context):
        arm = rig_for(context, self.armature)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a rig with an assembled body in this scene"
                        if self.armature else "Pick the character's rig: make it or its body the active object, or "
                                              "set Rig")
            return {"CANCELLED"}
        wanted = self.wanted()
        if not wanted:
            self.report({"ERROR"}, "Choose what to check the hands against: Face, Body, Other Hand or Props")
            return {"CANCELLED"}
        if self.use_range and self.frame_end < self.frame_start:
            self.report({"ERROR"}, f"End frame {self.frame_end} is before Start frame {self.frame_start}")
            return {"CANCELLED"}
        notes = []
        try:
            skins = PB.skin_meshes(context, arm)
            body, head = skins[0], (skins[1] if len(skins) > 1 else None)
            hands = hands_of(arm, body)
        except PB.Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        props = props_of(context, arm, skins)
        if H.PROP in wanted and not props:
            wanted.discard(H.PROP)
            notes.append("no prop is selected (select the props with the character)")
        if head is None and H.FACE in wanted:
            wanted.discard(H.FACE)
            notes.append(f"{arm.name} has no head mesh: the face isn't checked")
        if not wanted:
            self.report({"ERROR"}, "Nothing to check the hands against: " + "; ".join(notes))
            return {"CANCELLED"}
        for s in (0, 1):
            if not len(hands.vertices(s)):
                notes.append(f"{body.name} has no vertices weighted to the {H.SIDES[s]} hand: it isn't checked")
        used = skins + (props if H.PROP in wanted else [])
        out = [o.name for o in used if context.view_layer.objects.get(o.name) != o]
        if out:
            self.report({"ERROR"}, f"{', '.join(out)} isn't in the view layer: include its collection (its "
                                   "checkbox in the Outliner)")
            return {"CANCELLED"}
        frames = list(range(self.frame_start, self.frame_end + 1, self.frame_step)) if self.use_range else None
        kept = PB._Kept(context, skins, frame_change=frames is not None)
        try:
            kept.enable_skin(context)
            contacts, unsure = check(context, kept, body, head, hands, props, wanted, frames, self.min_depth)
        except PB.Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            kept.restore(context)

        now = kept.frame[0] + kept.frame[1]
        span = f"{frames[0]}-{frames[-1]}" if frames else f"{now:g}"
        against = H.targets_text(wanted, [o.name for o in props])
        arm[PROP_REPORT] = {"rig": arm.name, "body": body.name, "body_vertices": len(body.data.vertices),
                            "frames": span, "against": against, "min_depth_mm": float(self.min_depth),
                            "unsure": len(unsure), "contacts": [c.record() for c in contacts]}
        if not write_refusal(body):
            unpaint(body)                                       # the colours of an earlier check: not this one's
        if unsure:
            notes.append(f"{len(unsure)} hand vertices seem to go in but lie nearest an open edge (a hole in the "
                         "skin, the neck seam opened by an edit, a prop's edge), where the side can't be told: not "
                         "counted")
        for c in contacts:                                      # all in the Info log; the status bar shows the last
            self.report({"INFO"}, c.line())
        msg = H.summary(contacts, span, against)
        if contacts:
            msg += ". Click a contact in the Hand Contact Check panel to see it"
        self.report({"WARNING"} if contacts or notes else {"INFO"},
                    msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


class MFB_OT_hand_contact_show(bpy.types.Operator):
    """Go to this contact's deepest frame and colour its vertices on the body (MFB Hand Contact: Viewport Shading >
    Color > Attribute)"""
    bl_idname = "mfb.hand_contact_show"
    bl_label = "Show Hand Contact"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig")
    index: IntProperty(name="Contact", min=0)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        arm = context.scene.objects.get(self.armature)
        r = stored(arm) if arm is not None and arm.type == "ARMATURE" else None
        contacts = stored_contacts(arm) if r else []
        if not r or self.index >= len(contacts):
            self.report({"ERROR"}, "That contact is no longer there: run the Hand Contact Check again")
            return {"CANCELLED"}
        c = contacts[self.index]
        body = bpy.data.objects.get(str(r.get("body", "")))
        if body is None or body.type != "MESH" or len(body.data.vertices) != r.get("body_vertices"):
            self.report({"ERROR"}, "The body has changed since the check: run the Hand Contact Check again")
            return {"CANCELLED"}
        whole = int(np.floor(c.frame))
        context.scene.frame_set(whole, subframe=float(c.frame - whole))
        why = write_refusal(body)
        if why:
            self.report({"WARNING"}, f"Frame {c.frame:g}: {c.line()}. {why}: not coloured")
            return {"FINISHED"}
        paint(body, c)
        self.report({"INFO"}, f"Frame {c.frame:g}: {c.line()}; {len(c.vertices)} vertices coloured on {body.name} "
                              f"({H.COLOUR_ATTR}: Viewport Shading > Color > Attribute)")
        return {"FINISHED"}


class MFB_OT_hand_contact_clear(bpy.types.Operator):
    """Remove the Hand Contact Check's report from the rig and its colours from the body"""
    bl_idname = "mfb.hand_contact_clear"
    bl_label = "Clear"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        arm = context.scene.objects.get(self.armature)
        if arm is None or PROP_REPORT not in arm:
            self.report({"ERROR"}, "No Hand Contact Check report to clear")
            return {"CANCELLED"}
        r = stored(arm) or {}
        del arm[PROP_REPORT]
        body = bpy.data.objects.get(str(r.get("body", "")))
        if body is not None and body.type == "MESH" and not write_refusal(body):
            unpaint(body)
        self.report({"INFO"}, f"Hand Contact Check report cleared from {arm.name}")
        return {"FINISHED"}


class MFB_PT_hand_contact(bpy.types.Panel):
    bl_label = "Hand Contact Check"
    bl_idname = "MFB_PT_hand_contact"
    bl_parent_id = "MFB_PT_bind"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        arm = rig_for(context)
        col = layout.column(align=True)
        col.label(text="Where the fingers go into the face,")
        col.label(text="the body, the other hand or a prop.")
        row = layout.row()
        row.enabled = bool(bind.body_rigs(context.scene))
        row.operator(MFB_OT_hand_contact_check.bl_idname, icon="VIEW_PAN")
        r = stored(arm)
        if r is None:
            if arm is None and bind.body_rigs(context.scene):
                layout.label(text="Select the character to see its report", icon="INFO")
            return
        contacts = stored_contacts(arm)
        box = layout.box()
        head = box.row()
        head.label(text=f"{arm.name}, frame {r.get('frames', '')}: {len(contacts)} contact"
                        f"{'s' if len(contacts) != 1 else ''}", icon="INFO")
        op = head.operator(MFB_OT_hand_contact_clear.bl_idname, text="", icon="X")
        op.armature = arm.name
        if not contacts:
            box.label(text=f"No part of the hands goes into {r.get('against', '')}")
        col = box.column(align=True)
        for i, c in enumerate(contacts[:ROWS]):
            op = col.operator(MFB_OT_hand_contact_show.bl_idname, text=c.line(), icon="TIME")
            op.armature, op.index = arm.name, i
        if len(contacts) > ROWS:
            box.label(text=f"{len(contacts) - ROWS} more, less deep: see the Info editor")
        if r.get("unsure"):
            box.label(text=f"{r['unsure']} vertices nearest an open edge: not counted", icon="QUESTION")


CLASSES = (MFB_OT_hand_contact_check, MFB_OT_hand_contact_show, MFB_OT_hand_contact_clear, MFB_PT_hand_contact)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

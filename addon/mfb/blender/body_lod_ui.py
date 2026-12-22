"""Body Game LOD: see the body, hands first, at the level of detail a game shows it at.

The panel (under Body Shape) sets the LOD and says what it keeps of LOD 0's joints, helper joints and correctives, by
body part (core.body_lod). Preview shows that LOD's body mesh, run by the body's RigLogic at that LOD, through the
game LOD preview the face has (game_lod.start with kind "body"): the two share one preview per character, so starting
one ends the other. The Expression Editor has the same LOD and button next to its Game LOD, for a character whose head
and body share a skeleton.
"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty

from ..core import body_lod as BL
from . import body_ui, game_lod as G, pose_ui, rig


def _dna(arm):
    return pose_ui.working_dna(arm, "body")


def _face_rig(context):
    """The Expression Editor's character when its skeleton has the body rig too, or None."""
    st = getattr(context.scene, "mfb_expr", None)
    arm = st.armature if st is not None else None
    return arm if arm is not None and arm.type == "ARMATURE" and arm.get(rig.PROP_BODY_DNA) else None


_reach_cache: dict[tuple, tuple[object, int, BL.BodyLODReach]] = {}


def reach(arm, lod: int) -> BL.BodyLODReach | None:
    """What the body keeps at `lod`, once its working DNA is in memory (None before: reading it takes a moment, too
    long for drawing a panel)."""
    if not pose_ui.has_working_dna(arm, "body"):
        return None
    dna = _dna(arm)
    key = (rig.owner_key(arm), lod)
    hit = _reach_cache.get(key)
    if hit is None or hit[0] is not dna or hit[1] != pose_ui.commits:
        hit = _reach_cache[key] = (dna, pose_ui.commits, BL.body_lod_reach(dna, lod))
    return hit[2]


def _status(arm, lod: int, built: int, ran: bool) -> str:
    if not ran:
        return f"Showing body LOD {lod} meshes only: the body rig isn't running (Body Rig off in the Assembler?)"
    out = f"Showing body LOD {lod}" + (f" ({built} mesh{'es' if built != 1 else ''} built)" if built else "")
    r = reach(arm, lod)
    return out + (": " + BL.lost(r).partition(": ")[2] if r is not None and lod else "")


def _set(arm, value: int, st) -> None:
    if arm is None:
        return
    try:
        dna = _dna(arm)
    except Exception as exc:                    # a file opened elsewhere: the LOD is kept, the panel says why
        arm[G.PROP_BODY_LOD] = max(0, min(int(value), 3))
        st.status = f"The body DNA of {arm.name} can't be read: {exc}"
        return
    lod, moved = G.set_body_lod(arm, dna, value)
    st.status = _status(arm, lod, *moved) if moved is not None else ""


def _get_lod(self) -> int:
    arm = body_ui.body_rig(bpy.context)
    return G.body_lod(arm) if arm is not None else 0


def _set_lod(self, value: int) -> None:
    _set(body_ui.body_rig(bpy.context), value, self)


def _get_face_lod(self) -> int:
    arm = _face_rig(bpy.context)
    return G.body_lod(arm) if arm is not None else 0


def _set_face_lod(self, value: int) -> None:
    _set(_face_rig(bpy.context), value, self)


class MFB_BodyLODState(bpy.types.PropertyGroup):
    lod: IntProperty(name="Body LOD", min=0, max=3, get=_get_lod, set=_set_lod,
                     description="The level of detail the game shows this body at. The panel shows what it keeps of "
                                 "LOD 0's joints and correctives")
    face_lod: IntProperty(name="Body LOD", min=0, max=3, get=_get_face_lod, set=_set_face_lod,
                          description="The level of detail the game shows this character's body at (Body Game LOD, "
                                      "under Body Shape, says what it keeps)")
    status: StringProperty()


def _st(context) -> MFB_BodyLODState:
    return context.scene.mfb_body_lod


class MFB_OT_body_lod_preview(bpy.types.Operator):
    """Show the body at its game LOD: that LOD's mesh, run by the body rig at that LOD. Click again to go back"""
    bl_idname = "mfb.body_lod_preview"
    bl_label = "Preview Body LOD"
    bl_options = {"REGISTER", "UNDO"}
    face: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})     # the Expression Editor's character

    def _arm(self, context):
        return _face_rig(context) if self.face else body_ui.body_rig(context)

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None or _face_rig(context) is not None

    def execute(self, context):
        st, arm = _st(context), self._arm(context)
        if arm is None:
            self.report({"ERROR"}, "Pick a character assembled with a body (Body Shape)")
            return {"CANCELLED"}
        if G.previewing(arm, "body"):
            G.stop(arm)                         # allowed on a baked character: its bake plays again
            st.status = "Body game LOD preview off"
            return {"FINISHED"}
        if rig.baked(arm):
            self.report({"ERROR"}, rig.baked_message(arm))
            return {"CANCELLED"}
        if arm.get(rig.PROP_EDITING):
            self.report({"ERROR"}, "Finish editing the pose in the Pose Editor first")
            return {"CANCELLED"}
        face = G.previewing(arm, "head") or any(G.previewing(o) for o in G.partners(arm))
        try:
            dna = _dna(arm)
        except Exception as exc:
            self.report({"ERROR"}, f"The body DNA of {arm.name} can't be read: {exc}")
            return {"CANCELLED"}
        lod = max(0, min(G.body_lod(arm), dna.descriptor.lod_count - 1))
        st.status = _status(arm, lod, *G.start(arm, dna, lod, "body"))
        if face:
            self.report({"INFO"}, "The face's Game LOD preview is off: one game LOD preview runs at a time")
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_body_lod_report(bpy.types.Operator):
    """Read the body's DNA to show what its game LOD keeps"""
    bl_idname = "mfb.body_lod_report"
    bl_label = "Show What It Keeps"

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None

    def execute(self, context):
        arm = body_ui.body_rig(context)
        try:
            _dna(arm)
        except Exception as exc:
            self.report({"ERROR"}, f"The body DNA of {arm.name} can't be read: {exc}")
            return {"CANCELLED"}
        r = reach(arm, G.body_lod(arm))
        self.report({"INFO"}, BL.lost(r))
        return {"FINISHED"}


_COLUMNS = (("Joints", "joints"), ("Helpers", "helpers"), ("Correctives", "correctives"))


def draw_reach(layout, r: BL.BodyLODReach) -> None:
    """The LOD's mesh, then one line per body part: how many of LOD 0's joints, helper joints and correctives it
    keeps, in red where it keeps none of them."""
    col = layout.column(align=True)
    if r.vertices is not None and r.vertices_lod0:
        col.label(text=f"{', '.join(r.meshes)}: {r.vertices:,} of {r.vertices_lod0:,} vertices", icon="MESH_DATA")
    else:
        col.label(text=", ".join(r.meshes), icon="MESH_DATA")
    head = col.row()
    for text in ("", *(label for label, _ in _COLUMNS)):
        head.label(text=text)
    for p in r.parts:
        row = col.row()
        row.alert = any(k.of and not k.kept for k in (p.helpers, p.correctives))
        row.label(text=p.part)
        for _, kind in _COLUMNS:
            k = getattr(p, kind)
            row.label(text=k.text if k.of else "-")


class MFB_PT_body_lod(bpy.types.Panel):
    bl_label = "Body Game LOD"
    bl_idname = "MFB_PT_body_lod"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, st, arm = self.layout, _st(context), body_ui.body_rig(context)
        if arm is None:
            layout.label(text="Pick a character assembled with a body")
            return
        lod = G.body_lod(arm)
        row = layout.row(align=True)
        row.prop(st, "lod")
        row.operator("mfb.body_lod_preview", text="Preview", icon="HIDE_OFF", depress=G.previewing(arm, "body"))
        faces = {o for o in bpy.data.objects if o.type == "ARMATURE" and G.previewing(o, "head")}
        if arm in faces or (faces and faces & set(G.partners(arm))):       # (partners reads every bone: only then)
            layout.label(text="The face's Game LOD preview is on: Preview ends it", icon="INFO")
        r = reach(arm, lod)
        if r is None:
            layout.operator("mfb.body_lod_report", icon="FILE_REFRESH")
        elif lod:
            layout.label(text=f"LOD {lod} keeps, of LOD 0's:")
            draw_reach(layout, r)
        else:
            layout.label(text="LOD 0: the whole body rig. Pick a lower LOD")
        if st.status:
            layout.label(text=st.status, icon="INFO")


def draw_in_expression_editor(layout, context, arm) -> None:
    """The body's game LOD and its preview, next to the face's Game LOD, for a character with one skeleton."""
    if arm is None or not arm.get(rig.PROP_BODY_DNA):
        return
    row = layout.row(align=True)
    row.prop(_st(context), "face_lod")
    op = row.operator("mfb.body_lod_preview", text="Preview", icon="HIDE_OFF", depress=G.previewing(arm, "body"))
    op.face = True


CLASSES = (MFB_BodyLODState, MFB_OT_body_lod_preview, MFB_OT_body_lod_report, MFB_PT_body_lod)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_body_lod = PointerProperty(type=MFB_BodyLODState)


def unregister():
    del bpy.types.Scene.mfb_body_lod
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Clothing Correctives: sculpt how a garment should look in a body pose, and play that fix as the body bends.

A garment bound to the body (Bind to Body) bends with linear skinning only, so a sleeve folds flat on a bent elbow.
Here the fix is a shape key on the garment named after one of the body's RBF poses (lowerarm_l_in_90...), which
the body's RigLogic already works out from the joints: the body rig gives the key its pose's weight each time it
runs (rig.drive_correctives), so the fix shows live in Blender, and Export to Unreal writes it as a morph target of
that name.

Sculpt Garment makes a copy of the garment as it shows in the current pose (`CORRECTIVE_<garment>`), with what it
needs to take the sculpt back: the pose, its weight, the bones' deform matrices and the posed points. Apply takes
each point's move back to rest through its skinning (core.correctives) and adds it to the pose's shape key, divided
by the pose's weight, so the key at that weight gives the sculpted shape. A copy kept after Apply remembers what it
gave, so the next Apply adds only what was sculpted since. The garment must show as its vertices,
shape keys and one Armature modifier on the rig put it: the posed points are worked out here and checked against
what Blender shows, and anything else that moves it (another modifier, Preserve Volume) is refused.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, PointerProperty, StringProperty

from . import bind
from . import meshio as MIO
from . import rig
from ..core import correctives as C

PREFIX = "CORRECTIVE_"
PROP_COPY = "mfb_corrective_copy"       # sculpt copy: {"garment", "pose", "weight", "bones": {name: 16 floats}}
PROP_POSED = "mfb_corrective_posed"     # sculpt copy: the garment's points in the pose, its own space, flattened
PROP_APPLIED = "mfb_corrective_applied"  # sculpt copy kept after Apply: the points it gave the garment, as PROP_POSED
PROP_START = "mfb_corrective_start"     # sculpt copy: the pose's shape key when it was made (offsets), if it had one
MATCH = 1e-4                            # how far (relative to the garment's size) the worked-out pose may be off


class Refused(Exception):
    """Nothing was changed."""


# --------------------------------------------------------------------------- the garment and its rig


def rig_of(garment):
    """The body rig whose Armature modifier deforms `garment`, or None."""
    if garment is None or garment.type != "MESH":
        return None
    mods = [m for m in bind._active_armatures(garment) if m.object is not None]
    arm = mods[0].object if len(mods) == 1 else None
    return arm if arm is not None and arm.get(rig.PROP_BODY_RIG) and arm.get(rig.PROP_BODY_DNA) else None


def weights_now(arm) -> dict[str, float]:
    """The body's pose weights as its rig last ran (run first if it hasn't)."""
    rt = rig.runtime(arm, "body")
    if not rt.rig.rbf.last_weights:
        rig.update_body(arm, force=True)
    return rig.pose_weights(rt)


def _deform_matrices(garment, arm) -> dict[str, np.ndarray]:
    """{bone name: 4 x 4} deform matrix in the garment's own space, for its rig's deforming bones."""
    o = np.array(garment.matrix_world)
    a = np.array(arm.matrix_world)
    to_arm, from_arm = np.linalg.inv(a) @ o, np.linalg.inv(o) @ a
    out = {}
    for pb in arm.pose.bones:
        if pb.bone.use_deform:
            out[pb.name] = from_arm @ np.array(pb.matrix @ pb.bone.matrix_local.inverted()) @ to_arm
    return out


def _skin(garment, bones: dict[str, np.ndarray]) -> np.ndarray:
    """The garment's skinning matrices (vertices x 4 x 4) for these bone matrices and its vertex groups."""
    groups = {g.index: g.name for g in garment.vertex_groups}
    names = list(bones)
    index = {n: i for i, n in enumerate(names)}
    vs, bs, ws = [], [], []
    for v in garment.data.vertices:
        for g in v.groups:
            b = index.get(groups.get(g.group))
            if b is not None and g.weight > 0.0:
                vs.append(v.index)
                bs.append(b)
                ws.append(g.weight)
    mats = np.stack([bones[n] for n in names]) if names else np.zeros((0, 4, 4))
    return C.skin_matrices(len(garment.data.vertices), vs, bs, ws, mats)


def _shown(context, obj) -> np.ndarray:
    graph = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    me = ev.to_mesh()
    try:
        return MIO.positions(me, np.float64)
    finally:
        ev.to_mesh_clear()


def _checked(context, garment, arm) -> tuple[dict, np.ndarray]:
    """The bone matrices and the garment's posed points, worked out and checked against what Blender shows."""
    if garment.mode != "OBJECT":
        raise Refused(f"{garment.name} is in {garment.mode.title()} Mode: go back to Object Mode")
    bones = _deform_matrices(garment, arm)
    posed = C.deform(bind._shaped_points(garment, correctives=True), _skin(garment, bones))
    shown = _shown(context, garment)
    size = float(np.ptp(posed, axis=0).max()) if len(posed) else 0.0
    if len(shown) != len(posed) or np.abs(shown - posed).max() > MATCH * max(size, 1e-9):
        raise Refused(f"{garment.name} isn't shown as its shape keys and its Armature modifier put it (another "
                      f"modifier, Preserve Volume, or Multi Modifier): turn those off first")
    return bones, posed


# --------------------------------------------------------------------------- sculpt and apply


def sculpt(context, garment, pose: str) -> bpy.types.Object:
    """Make the copy of the garment in the current pose to sculpt the fix on (see the module)."""
    arm = rig_of(garment)
    if arm is None:
        raise Refused(f"{garment.name} isn't bound to a body rig that runs: bind it with Bind to Body first")
    if arm.get(rig.PROP_EDITING) == "body":
        raise Refused("Finish editing the pose in the Pose Editor first")
    if rig.baked(arm):
        raise Refused(rig.baked_message(arm))
    rig.update_body(arm, force=True)
    weights = rig.pose_weights(rig.runtime(arm, "body"))
    if not pose:
        top = C.strongest(weights)
        if not top:
            raise Refused(f"The body of {arm.name} is in none of its poses: bend a joint (an elbow, a knee) first")
        pose = top[0][0]
    if pose not in weights:
        raise Refused(f"{arm.name}'s body has no pose {pose}")
    w = weights[pose]
    if w < C.LEAST:
        raise Refused(f"The body is barely in {pose} (weight {w:.2f}): pose it so the weight is at least {C.LEAST}")
    bones, posed = _checked(context, garment, arm)
    me = garment.data.copy()
    copy = bpy.data.objects.new(f"{PREFIX}{garment.name}", me)
    for coll in garment.users_collection or [context.scene.collection]:
        coll.objects.link(copy)
    copy.shape_key_clear()
    MIO.set_positions(me, posed)
    me.update()
    copy.matrix_world = garment.matrix_world.copy()
    copy[PROP_COPY] = {"garment": garment, "pose": pose, "weight": w,
                       "bones": {n: m.astype(np.float64).ravel().tolist() for n, m in bones.items()}}
    copy[PROP_POSED] = posed.ravel().tolist()
    kb = garment.data.shape_keys.key_blocks.get(pose) if garment.data.shape_keys else None
    if kb is not None:
        copy[PROP_START] = (MIO.key_positions(kb, np.float64)
                            - MIO.key_positions(kb.relative_key, np.float64)).ravel().tolist()
    garment.hide_set(True)
    for o in context.view_layer.objects:
        o.select_set(False)
    copy.select_set(True)
    context.view_layer.objects.active = copy
    return copy


def copy_of(context):
    obj = context.active_object
    return obj if obj is not None and PROP_COPY in obj else None


def apply(context, copy, keep: bool = False) -> tuple[bpy.types.Object, str, float]:
    """Add the fix sculpted on the copy (what is new since its last Apply, for a copy that was kept) to its pose's
    shape key on the garment. Returns (garment, pose, how far the fix moves a point at most, in the garment's
    units)."""
    rec = copy[PROP_COPY]
    garment, pose, w = rec["garment"], rec["pose"], float(rec["weight"])
    if garment is None or garment.name not in bpy.data.objects:
        raise Refused(f"The garment {copy.name} was made from is gone")
    posed = np.asarray(copy[PROP_POSED], np.float64).reshape(-1, 3)
    if copy.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    shown = _shown(context, copy)
    if len(shown) != len(posed) or len(garment.data.vertices) != len(posed):
        raise Refused(f"{copy.name} or {garment.name} no longer has the vertices it had: apply the copy's "
                      f"modifiers (a Multires sculpt: Apply Base first), or Sculpt Garment again")
    inside = np.array(garment.matrix_world.inverted() @ copy.matrix_world)
    shown = shown @ inside[:3, :3].T + inside[:3, 3]
    bones = {n: np.asarray(m, np.float64).reshape(4, 4) for n, m in rec["bones"].items()}
    given = np.asarray(copy.get(PROP_APPLIED, copy[PROP_POSED]), np.float64).reshape(-1, 3)
    moves = C.to_rest(_skin(garment, bones), shown - given)
    me = garment.data
    if me.shape_keys is None:
        garment.shape_key_add(name="Basis", from_mix=False)
    blocks = me.shape_keys.key_blocks
    kb = blocks.get(pose)
    if kb is None:
        kb = garment.shape_key_add(name=pose, from_mix=False)
        kb.relative_key = me.shape_keys.reference_key
        if PROP_START in copy:              # removed since: the copy shows the fix the garment had then
            start = np.asarray(copy[PROP_START], np.float64).reshape(-1, 3)
            MIO.set_key_positions(kb, MIO.key_positions(kb.relative_key, np.float64) + start)
    base = MIO.key_positions(kb.relative_key, np.float64)
    offsets = C.corrective(MIO.key_positions(kb, np.float64) - base, moves, w)
    MIO.set_key_positions(kb, base + offsets)
    kb.slider_min, kb.slider_max = 0.0, 1.0
    names = list(garment.get(rig.PROP_CORRECTIVES, []))
    if pose not in names:
        garment[rig.PROP_CORRECTIVES] = names + [pose]
    me.update()
    garment.hide_set(False)
    if keep:
        copy[PROP_APPLIED] = shown.ravel().tolist()
    else:
        copy_me = copy.data
        bpy.data.objects.remove(copy)
        if not copy_me.users:
            bpy.data.meshes.remove(copy_me)
    arm = rig_of(garment)
    if arm is not None:
        rig.drive_correctives(arm, rig.runtime(arm, "body"))
    for o in context.view_layer.objects:
        o.select_set(o == garment)
    context.view_layer.objects.active = garment
    return garment, pose, float(np.linalg.norm(offsets, axis=1).max(initial=0.0))


def remove(garment, pose: str) -> bool:
    """Remove a corrective: its shape key and its name in the garment's list. A sculpt copy kept from it can be applied
    again, whole."""
    names = list(garment.get(rig.PROP_CORRECTIVES, []))
    if pose not in names:
        return False
    keys = garment.data.shape_keys
    kb = keys.key_blocks.get(pose) if keys else None
    if kb is not None:
        garment.shape_key_remove(kb)
    for o in bpy.data.objects:
        rec = o.get(PROP_COPY)
        if rec is not None and rec.get("garment") == garment and rec.get("pose") == pose and PROP_APPLIED in o:
            del o[PROP_APPLIED]
    names.remove(pose)
    if names:
        garment[rig.PROP_CORRECTIVES] = names
    else:
        del garment[rig.PROP_CORRECTIVES]
    return True


# --------------------------------------------------------------------------- operators and panel


def _st(context):
    return context.scene.mfb_correctives


class MFB_CorrectiveState(bpy.types.PropertyGroup):
    pose: StringProperty(name="Pose", description="The body pose the fix plays in. Empty: the pose the body is most "
                                                  "in when you click Sculpt Garment")
    keep_copy: BoolProperty(name="Keep Copy", default=False,
                            description="Keep the sculpt copy after Apply, hidden, to sculpt more and apply again")
    status: StringProperty()


class MFB_OT_corrective_sculpt(bpy.types.Operator):
    """Make a copy of the selected garment as it shows in the current body pose, to sculpt how it should look"""
    bl_idname = "mfb.corrective_sculpt"
    bl_label = "Sculpt Garment"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.active_object is not None and \
            context.active_object.type == "MESH" and PROP_COPY not in context.active_object

    def execute(self, context):
        try:
            copy = sculpt(context, context.active_object, _st(context).pose.strip())
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        rec = copy[PROP_COPY]
        _st(context).status = f"Sculpt {copy.name} for {rec['pose']} (weight {rec['weight']:.2f}), then Apply"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_OT_corrective_apply(bpy.types.Operator):
    """Add the fix sculpted on the copy to the garment, as a shape key its body pose plays"""
    bl_idname = "mfb.corrective_apply"
    bl_label = "Apply"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return copy_of(context) is not None

    def execute(self, context):
        copy = copy_of(context)
        keep = _st(context).keep_copy
        try:
            garment, pose, most = apply(context, copy, keep)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if keep:
            copy.hide_set(True)
        _st(context).status = f"{garment.name}: {pose} moves it by up to {most:.4g}"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_OT_corrective_remove(bpy.types.Operator):
    """Remove this corrective from the garment (its shape key)"""
    bl_idname = "mfb.corrective_remove"
    bl_label = "Remove Corrective"
    bl_options = {"REGISTER", "UNDO"}
    pose: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and bool(obj.get(rig.PROP_CORRECTIVES))

    def execute(self, context):
        if not remove(context.active_object, self.pose):
            self.report({"ERROR"}, f"{context.active_object.name} has no corrective {self.pose}")
            return {"CANCELLED"}
        return {"FINISHED"}


class MFB_OT_corrective_pick(bpy.types.Operator):
    """Fix the garment for this pose"""
    bl_idname = "mfb.corrective_pick"
    bl_label = "Pick Pose"
    bl_options = {"INTERNAL"}
    pose: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _st(context).pose = self.pose
        return {"FINISHED"}


class MFB_PT_correctives(bpy.types.Panel):
    bl_label = "Clothing Correctives"
    bl_idname = "MFB_PT_correctives"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = _st(context)
        layout = self.layout
        obj = context.active_object
        copy = copy_of(context)
        if copy is not None:
            rec = copy[PROP_COPY]
            layout.label(text=f"{copy.name}: {rec['pose']} at {rec['weight']:.2f}", icon="SCULPTMODE_HLT")
            layout.prop(st, "keep_copy")
            layout.operator(MFB_OT_corrective_apply.bl_idname, icon="CHECKMARK")
        else:
            arm = rig_of(obj)
            if arm is None:
                layout.label(text="Select a garment bound to the body", icon="INFO")
            else:
                col = layout.column(align=True)
                top = C.strongest(rig.pose_weights(rig.runtime(arm, "body")))
                if not top:
                    col.label(text="Bend a joint: the body is in no pose", icon="INFO")
                for name, w in top:
                    op = col.operator(MFB_OT_corrective_pick.bl_idname, text=f"{name}  {w:.2f}",
                                      depress=name == st.pose, emboss=True)
                    op.pose = name
            layout.prop(st, "pose")
            row = layout.row()
            row.enabled = arm is not None
            row.operator(MFB_OT_corrective_sculpt.bl_idname, icon="SCULPTMODE_HLT")
        names = list(obj.get(rig.PROP_CORRECTIVES, [])) if obj is not None and copy is None else []
        if names:
            box = layout.box()
            box.label(text=f"{obj.name}'s correctives:")
            keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else {}
            for name in names:
                row = box.row(align=True)
                kb = keys.get(name) if keys else None
                row.label(text=f"{name}  {kb.value:.2f}" if kb else f"{name} (shape key gone)")
                row.operator(MFB_OT_corrective_remove.bl_idname, text="", icon="X").pose = name
        if st.status:
            layout.label(text=st.status)


CLASSES = (MFB_CorrectiveState, MFB_OT_corrective_sculpt, MFB_OT_corrective_apply, MFB_OT_corrective_remove,
           MFB_OT_corrective_pick, MFB_PT_correctives)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_correctives = PointerProperty(type=MFB_CorrectiveState)


def unregister():
    del bpy.types.Scene.mfb_correctives
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

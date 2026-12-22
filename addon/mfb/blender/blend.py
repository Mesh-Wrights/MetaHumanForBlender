"""Character Blend (Expression Editor): mix other MetaHumans' faces into the Head Rig's, region by region.

The base is the Expression Editor's Head Rig. Each other character is an assembled head rig whose LOD 0 head has the
same topology (the same MetaHuman version), with a mix per region: head shape, jaw, mouth, nose and eyes
(core.blend). Its neutral is read from its working DNA: what it has applied, not an edit still on its Basis. It is
lined up with the base at the neck first, so the shapes mix, not where the characters stand.

Preview puts the blend on the base head's Basis, where Apply Neutral reads it (the shape keys keep their offsets);
Back to Base puts the DNA's neutral back. Apply does what Neutral From Mesh does with the blend: the head takes it,
then Apply Neutral runs, with the Neutral Pose tab's Match Joints, Update Lower LODs, Eyes and Teeth Follow and Neck.
The base's expressions stay its own, on the new face.

A region can be painted: while the base head has a vertex group "MFB Blend <Region>" (Regions to Vertex Groups makes
them), its weights are that region's.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import CollectionProperty, FloatProperty, IntProperty, PointerProperty

from ..core import blend as B
from ..core import wrap as W
from ..dna.reader import read_dna
from . import expression_ui as XU
from . import pose_ui, rig

PROP_PREVIEW = "mfb_blend_preview"      # on the base head: a digest of the Basis a Preview put there
GROUP = "MFB Blend {}"                  # a painted region on the base head


def group_name(region: str) -> str:
    return GROUP.format(B.LABELS[region])


def _state(context):
    return context.scene.mfb_blend


def _is_head_rig(o) -> bool:
    return o is not None and o.type == "ARMATURE" and bool(o.get("mfb_head_dna"))


def _other_poll(item, obj) -> bool:
    expr = getattr(item.id_data, "mfb_expr", None)          # item.id_data: the scene
    return _is_head_rig(obj) and obj != getattr(expr, "armature", None)


class MFB_BlendOther(bpy.types.PropertyGroup):
    armature: PointerProperty(type=bpy.types.Object, name="Character", poll=_other_poll,
                              description="Another MetaHuman's head rig, of the same MetaHuman version as the base")
    head: FloatProperty(name=B.LABELS["head"], default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                        description="How much of this character the rest of the head takes: the skull, forehead, "
                                    "cheeks, ears and neck")
    jaw: FloatProperty(name=B.LABELS["jaw"], default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                       description="How much of this character the chin and the jaw line take")
    mouth: FloatProperty(name=B.LABELS["mouth"], default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                         description="How much of this character the lips and the mouth around them take")
    nose: FloatProperty(name=B.LABELS["nose"], default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                        description="How much of this character the nose takes")
    eyes: FloatProperty(name=B.LABELS["eyes"], default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                        description="How much of this character the eyes' lids and corners take")

    def mixes(self) -> list[float]:
        return [float(getattr(self, r)) for r in B.REGIONS]


class MFB_BlendState(bpy.types.PropertyGroup):
    others: CollectionProperty(type=MFB_BlendOther)
    softness: FloatProperty(name="Soft Edges", default=1.0, min=0.0, max=3.0,
                            description="How far each region fades into the next: 0 is the sharpest, 1 as made, "
                                        "3 three times as far. A painted region (MFB Blend vertex group) is used as "
                                        "painted")


# --------------------------------------------------------------------------- the blend


_weights: dict[tuple, np.ndarray] = {}          # (topology, softness): region weights, without painted groups
_others: dict[str, object] = {}                 # DNA path: that DNA read without blend shapes, for a head not in use


def _region_weights(mesh, softness: float) -> np.ndarray:
    key = (XU._topology_key(mesh), round(float(softness), 4))
    if key not in _weights:
        try:
            head = W.Head(mesh)
        except W.NotAHead as exc:
            raise XU._Refused(f"The head isn't a MetaHuman head's LOD 0 ({exc}): Character Blend finds the regions "
                              f"by the MetaHuman UV layout") from exc
        _weights.clear()
        _weights[key] = B.region_weights(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs,
                                         mesh.faces, head.outside, softness)
    return _weights[key]


def painted(head, weights: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The region weights with the base head's MFB Blend vertex groups in place of their regions, and the regions
    taken from groups."""
    out, used = weights.copy(), []
    for r, region in enumerate(B.REGIONS[1:], 1):
        group = head.vertex_groups.get(group_name(region))
        if group is None:
            continue
        col = np.zeros(len(out))
        gi = group.index
        for v in head.data.vertices:
            for g in v.groups:
                if g.group == gi:
                    col[v.index] = g.weight
        out[:, r] = np.clip(col, 0.0, 1.0)
        used.append(B.LABELS[region])
    return out, used


def _other_dna(o):
    """The other character's working head DNA: the one in memory, or its file read without blend shapes."""
    if pose_ui.has_working_dna(o, "head"):
        return pose_ui.working_dna(o, "head")
    path = o["mfb_head_dna"]
    if path not in _others:
        try:
            dna = read_dna(path, blend_shapes=False)
        except (OSError, ValueError) as exc:
            raise XU._Refused(f"Can't read the head DNA of {o.name} ({exc})") from exc
        if len(_others) >= 4:
            _others.clear()
        _others[path] = dna
    return _others[path]


def _base(context):
    """(base armature, its head, the head's mesh index, the DNA, its space), or _Refused."""
    arm = XU._arm(context)
    if arm is None:
        raise XU._Refused("Pick the base character as the Expression Editor's Head Rig")
    head, mi, why = XU._target_head(arm, shapes=False)
    if head is None:
        raise XU._Refused(why)
    if head.mode == "EDIT" or head.data.is_editmode:
        raise XU._Refused(f"{head.name} is in Edit Mode: switch to Object Mode first")
    dna = XU._dna(arm)
    return arm, head, mi, dna, XU._space(arm, dna)


def basis_state(head, mesh, space) -> str:
    """"DNA" when the head's Basis is its DNA's neutral, "PREVIEW" when it is the last Preview, else "EDITED"."""
    basis = XU._basis_coords(head)
    if pose_ui.unchanged_vertices(space, mesh.positions, basis).all():
        return "DNA"
    if head.get(PROP_PREVIEW) == XU._digest(basis):
        return "PREVIEW"
    return "EDITED"


def _not_free(head, mesh, space) -> None:
    if basis_state(head, mesh, space) == "EDITED":
        raise XU._Refused(f"{head.name} has a reshaped neutral that isn't applied: click Apply Neutral to keep it, "
                          f"or undo it, then blend")


def in_base_dna(dna, space, odna, ospace, points) -> np.ndarray:
    """Another DNA's points in the base DNA's axes and units. Not through Blender: each character has the units it
    was assembled in (metres or centimetres)."""
    scale = XU._cm_per_unit(odna) / XU._cm_per_unit(dna)
    return (np.asarray(points, np.float64) @ ospace.C.T) @ space.C * scale


def compute(context) -> tuple[object, object, np.ndarray, list[str]]:
    """(base armature, its head, the blend as the head's Basis points, notes), or _Refused with nothing changed."""
    st = _state(context)
    arm, head, mi, dna, space = _base(context)
    picked = [o for o in st.others if o.armature is not None]
    if not picked:
        raise XU._Refused("Add another character to blend with")
    for o in picked:
        if o.armature == arm or rig.owner_key(o.armature) == rig.owner_key(arm):
            raise XU._Refused(f"{o.armature.name} is the base: pick another character")
        if not _is_head_rig(o.armature):
            raise XU._Refused(f"{o.armature.name} isn't an assembled head rig")
    if len({rig.owner_key(o.armature) for o in picked}) < len(picked):
        raise XU._Refused("A character is in the list twice: remove one")
    if not any(any(o.mixes()) for o in picked):
        raise XU._Refused("Every mix is 0: nothing would change. Raise a slider")
    mesh = dna.meshes[mi]
    name = dna.definition.mesh_names[mi]
    try:
        seam = W.Head(mesh).seam
    except W.NotAHead as exc:
        raise XU._Refused(f"{head.name} isn't a MetaHuman head's LOD 0 ({exc})") from exc
    base = mesh.positions.astype(np.float64)
    others, notes = [], []
    for o in picked:
        odna = _other_dna(o.armature)
        names = odna.definition.mesh_names
        if name not in names or odna.meshes[names.index(name)] is None:
            raise XU._Refused(f"The DNA of {o.armature.name} has no {name}")
        k = names.index(name)
        omesh = odna.meshes[k]
        why = B.same_topology(mesh, omesh)
        if why:
            raise XU._Refused(f"Can't blend {o.armature.name} into {arm.name}: its head has {why}. Character Blend "
                              f"mixes MetaHumans of the same version")
        ospace = XU._space(o.armature, odna)
        pts = in_base_dna(dna, space, odna, ospace, omesh.positions)
        others.append(B.line_up(base, pts, seam))
        ohead = next((h for h in XU._head_meshes(o.armature) if int(h.get("mfb_mesh_index", -1)) == k), None)
        if ohead is not None and len(ohead.data.vertices) == len(omesh.positions) and not \
                pose_ui.unchanged_vertices(ospace, omesh.positions, XU._basis_coords(ohead)).all():
            notes.append(f"{ohead.name} has a reshaped neutral that isn't applied: its DNA's neutral was used")
    weights, used = painted(head, _region_weights(mesh, st.softness))
    if used:
        notes.append(f"painted regions used: {', '.join(used)}")
    mixes = np.array([o.mixes() for o in picked])
    new = B.blend(base, others, B.amounts(weights, mixes))
    return arm, head, XU._to_blender(space, new), notes


# --------------------------------------------------------------------------- operators


class MFB_OT_blend_add(bpy.types.Operator):
    """Add a character to blend into the base"""
    bl_idname = "mfb.blend_add"
    bl_label = "Add Character"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = _state(context)
        base = context.scene.mfb_expr.armature
        taken = {o.armature for o in st.others}
        item = st.others.add()
        item.armature = next((o for o in context.scene.objects
                              if _is_head_rig(o) and o != base and o not in taken), None)
        return {"FINISHED"}


class MFB_OT_blend_remove(bpy.types.Operator):
    """Take this character out of the blend"""
    bl_idname = "mfb.blend_remove"
    bl_label = "Remove Character"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty()

    def execute(self, context):
        st = _state(context)
        if 0 <= self.index < len(st.others):
            st.others.remove(self.index)
        return {"FINISHED"}


class MFB_OT_blend_preview(XU._ExprOp):
    """Show the blend on the base head's Basis. Nothing is stored in the DNA: Apply keeps it, Back to Base drops it"""
    bl_idname = "mfb.blend_preview"
    bl_label = "Preview"

    def execute(self, context):
        try:
            arm, head, points, notes = compute(context)
            dna = XU._dna(arm)
            mi = int(head["mfb_mesh_index"])
            space = XU._space(arm, dna)
            _not_free(head, dna.meshes[mi], space)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        XU._end_game_preview(self, arm)
        moved = np.linalg.norm(points - space.points(dna.meshes[mi].positions), axis=1).max() / space.s * \
            XU._cm_per_unit(dna)
        XU._set_basis(head, points)
        head[PROP_PREVIEW] = XU._digest(XU._basis_coords(head))
        st = XU._st(context)
        st.status = (f"Preview: the blend moves {head.name} up to {moved:.2f} cm. Apply to keep it, Back to Base "
                     f"to drop it")
        self.report({"INFO"}, st.status)
        for note in notes:
            self.report({"WARNING"}, note)
        return {"FINISHED"}


class MFB_OT_blend_reset(XU._ExprOp):
    """Put the base head's neutral from its DNA back on its Basis, ending a Preview"""
    bl_idname = "mfb.blend_reset"
    bl_label = "Back to Base"

    def execute(self, context):
        try:
            arm, head, mi, dna, space = _base(context)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        mesh = dna.meshes[mi]
        state = basis_state(head, mesh, space)
        if state == "EDITED":
            self.report({"ERROR"}, f"{head.name} was changed after the Preview: undo that first, or Apply Neutral "
                                   f"to keep it")
            return {"CANCELLED"}
        if PROP_PREVIEW in head:
            del head[PROP_PREVIEW]
        if state == "DNA":
            self.report({"INFO"}, f"{head.name} already shows its own neutral")
            return {"CANCELLED"}
        XU._set_basis(head, space.points(mesh.positions))
        XU._st(context).status = f"{head.name} shows its own neutral again"
        self.report({"INFO"}, XU._st(context).status)
        return {"FINISHED"}


class MFB_OT_blend_apply(XU._ExprOp):
    """Make the blend the base's neutral: the head takes it, then Apply Neutral runs, with the Neutral Pose tab's
    Match Joints, Update Lower LODs, Eyes and Teeth Follow and Neck"""
    bl_idname = "mfb.blend_apply"
    bl_label = "Apply Blend"

    def execute(self, context):
        bare = set()
        try:
            arm, head, points, notes = compute(context)
            dna = XU._dna(arm)
            mi = int(head["mfb_mesh_index"])
            _not_free(head, dna.meshes[mi], XU._space(arm, dna))
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        XU._end_game_preview(self, arm)
        before = XU._Geometry([head])
        try:
            shift = XU._set_basis(head, points)
        except BaseException:
            before.restore()
            raise
        try:
            done = XU._apply_neutral(self, context, before, bare)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if done == {"CANCELLED"} and np.abs(shift).max() > 0:      # the Preview was on the head, the DNA has it
            done = {"FINISHED"}
        if done == {"FINISHED"}:
            if PROP_PREVIEW in head:
                del head[PROP_PREVIEW]
            XU._warn_unchecked(self, bare)
            for note in notes:
                self.report({"WARNING"}, note)
        return done


class MFB_OT_blend_regions(XU._ExprOp):
    """Put the blend's regions (jaw, mouth, nose, eyes) into vertex groups on the base head, MFB Blend <Region>, to
    see or paint them: while a group exists, the blend uses its weights for that region. Delete a group to go back
    to the region as made"""
    bl_idname = "mfb.blend_regions"
    bl_label = "Regions to Vertex Groups"

    def execute(self, context):
        try:
            arm, head, mi, dna, space = _base(context)
            weights = _region_weights(dna.meshes[mi], _state(context).softness)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for r, region in enumerate(B.REGIONS[1:], 1):
            old = head.vertex_groups.get(group_name(region))
            if old is not None:
                head.vertex_groups.remove(old)
            group = head.vertex_groups.new(name=group_name(region))
            for w in np.unique(np.round(weights[:, r], 3)):
                if w > 0:
                    group.add(np.flatnonzero(np.round(weights[:, r], 3) == w).tolist(), float(w), "REPLACE")
        self.report({"INFO"}, f"{head.name}: the regions are in the vertex groups "
                              f"{', '.join(group_name(r) for r in B.REGIONS[1:])}")
        return {"FINISHED"}


class MFB_PT_character_blend(bpy.types.Panel):
    bl_label = "Character Blend"
    bl_idname = "MFB_PT_character_blend"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def draw(self, context):
        st, ex = _state(context), XU._st(context)
        layout = self.layout
        layout.label(text=f"Base: {ex.armature.name} (the Head Rig)", icon="ARMATURE_DATA")
        for i, item in enumerate(st.others):
            box = layout.box()
            row = box.row(align=True)
            row.prop(item, "armature", text="")
            row.operator("mfb.blend_remove", text="", icon="X").index = i
            col = box.column(align=True)
            for region in B.REGIONS:
                col.prop(item, region, slider=True)
        layout.operator("mfb.blend_add", icon="ADD")
        layout.prop(st, "softness")
        layout.label(text="Applies with:")
        col = layout.column(align=True)
        col.prop(ex, "match_joints"); col.prop(ex, "transfer_lods"); col.prop(ex, "follow_eyes")
        layout.prop(ex, "neck")
        if not ex.follow_eyes and any(item.eyes or item.mouth or item.jaw or item.head for item in st.others):
            layout.label(text="The eyeballs and teeth stay: turn on Eyes and Teeth Follow", icon="ERROR")
        row = layout.row(align=True)
        row.operator("mfb.blend_preview", icon="HIDE_OFF")
        row.operator("mfb.blend_reset", icon="LOOP_BACK")
        layout.operator("mfb.blend_apply", icon="CHECKMARK")
        layout.operator("mfb.blend_regions", icon="GROUP_VERTEX")


CLASSES = (MFB_BlendOther, MFB_BlendState, MFB_OT_blend_add, MFB_OT_blend_remove, MFB_OT_blend_preview,
           MFB_OT_blend_reset, MFB_OT_blend_apply, MFB_OT_blend_regions, MFB_PT_character_blend)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_blend = PointerProperty(type=MFB_BlendState)


def unregister():
    _weights.clear()
    _others.clear()
    del bpy.types.Scene.mfb_blend
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

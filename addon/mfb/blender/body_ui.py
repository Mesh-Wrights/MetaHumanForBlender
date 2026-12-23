"""Body Shape: give the character's DNA the body resculpted in Blender.

Apply Body stores the body's reshaped LOD 0 mesh (its Basis) in the body DNA's working copy, carries it to the lower
LODs and moves the joints of the arms, hands, legs and feet with it (core.body says how). The joints of the torso,
shoulders, hips, neck and head stay, and so does the edge of the neck, which meets the head: the head's DNA has them
too. Each apply writes a working copy of its own, so undo gives back the DNA as well as the scene.
Body From Mesh takes the shape from another mesh with the body's LOD 0 topology (a body sculpted elsewhere, a scan
wrapped to it): the mesh becomes the body's Basis, then Apply Body runs.
"""
from __future__ import annotations

import copy

import bpy
import numpy as np
from bpy.props import BoolProperty, PointerProperty, StringProperty

from ..core import body as B
from ..core import expression as X
from ..core import normals as N
from . import build, fit_report, nail_maker, penetration, pose_ui, rig, rings
from . import expression_ui as XU

TURNED_DEGREES = 3.0        # a limb that turns by more is reported
PULLED_CM = 2.0             # so is a shape that moves this far around a joint that stays


def _is_body(obj) -> bool:
    return obj.type == "ARMATURE" and bool(obj.get(rig.PROP_BODY_DNA))


class MFB_BodyState(bpy.types.PropertyGroup):
    armature: PointerProperty(type=bpy.types.Object, name="Body Rig", poll=lambda s, o: _is_body(o),
                              description="The character whose body is applied. Empty: the active one, or the only one")
    match_joints: BoolProperty(name="Match Joints", default=True,
                               description="Move the joints of the arms, hands, legs and feet with the reshaped body. "
                                           "The torso, shoulder, hip, neck and head joints always stay")
    transfer_lods: BoolProperty(name="Update Lower LODs", default=True,
                                description="Give the body's lower levels of detail the same change")
    source_mesh: PointerProperty(type=bpy.types.Object, name="Mesh", poll=lambda s, o: o.type == "MESH",
                                 description="A mesh with the body's LOD 0 topology, in the same vertex order, for "
                                             "Body From Mesh: a body sculpted in another application, a scan "
                                             "wrapped to the body...")
    status: StringProperty()


def _st(context) -> MFB_BodyState:
    return context.scene.mfb_body


def body_rig(context):
    """The character picked in the panel; with none picked, the active object if it is one (or a mesh of one), else
    the scene's only one."""
    picked = _st(context).armature
    if picked is not None:
        return picked if _is_body(picked) and context.scene.objects.get(picked.name) == picked else None
    active = context.active_object
    for obj in (active, active.parent if active is not None else None):
        if obj is not None and _is_body(obj):
            return obj
    rigs = [o for o in context.scene.objects if _is_body(o)]
    return rigs[0] if len(rigs) == 1 else None


def _skins(dna) -> list[int]:
    """The index of the body DNA's skin mesh at each LOD, LOD 0 first: body_lod<n>_mesh, else the LOD's largest mesh
    (as assembly picks it)."""
    d, out = dna.definition, []
    for lod in range(dna.descriptor.lod_count):
        found = [int(k) for k in d.lod_meshes.for_lod(lod) if dna.meshes[int(k)] is not None]
        if found:
            out.append(max(found, key=lambda k: (d.mesh_names[k] == f"body_lod{lod}_mesh", len(dna.meshes[k].positions))))
        elif lod == 0:
            return []
    return list(dict.fromkeys(out))


def _body_mesh(arm, dna, k: int, skin: bool = False):
    """The assembled object of the body DNA's mesh `k`, or None when it wasn't assembled. Raises XU._Refused when
    there are several (a duplicate), when it no longer has its DNA mesh's vertices in their order, when it isn't where
    its armature is (the DNA has the vertices in the armature's space), when another object has the same mesh
    datablock, or, for the LOD 0 `skin`, when it isn't the one assembly recorded (a copy of it, kept
    as a garment, say)."""
    name = dna.definition.mesh_names[k]
    objs = [o for o in arm.children if o.type == "MESH" and o.get(build.PROP_ROLE) == "body"
            and int(o.get(build.PROP_MESH_INDEX, -1)) == k and rig.PROP_PREVIEW_MESH not in o]
    if len(objs) > 1:
        raise XU._Refused(f"{arm.name} has {len(objs)} meshes for {name} ({', '.join(o.name for o in objs)}): delete "
                          f"the copies, or unparent them from the armature")
    if not objs:
        return None
    obj, mesh = objs[0], dna.meshes[k]
    if skin:
        recorded, why = penetration._lod0([arm], "body")
        if recorded != obj:
            raise XU._Refused(why or f"{obj.name} isn't the LOD 0 body {arm.name} was assembled with")
    # (not matrix_world: Blender doesn't keep it up to date in a collection excluded from the view layer)
    if np.abs(np.array(obj.matrix_parent_inverse @ obj.matrix_basis) - np.eye(4)).max() > 1e-5:
        raise XU._Refused(f"{obj.name} was moved, turned or scaled in Object Mode, or its origin was: apply its "
                          f"transforms first (Object > Apply > All Transforms)")
    _check_own_data(obj, "mesh")
    if obj.mode != "OBJECT":
        raise XU._Refused(f"{obj.name} is in {obj.mode.replace('_', ' ').title()} Mode: go back to Object Mode first")
    if len(obj.data.vertices) != len(mesh.positions):
        raise XU._Refused(f"{obj.name} has {len(obj.data.vertices)} vertices and its DNA mesh {len(mesh.positions)}: "
                          f"its topology was changed. Assemble the body again")
    if not build.same_corners(obj.data, mesh):
        raise XU._Refused(f"The faces of {obj.name} are no longer its DNA mesh's, in their order: its topology was "
                          f"changed. Assemble the body again")
    return obj


def _check_own_data(obj, what: str) -> None:
    """Raise XU._Refused when other objects (linked duplicates) have this object's datablock: they would change too,
    and not their DNA."""
    others = [o.name for o in bpy.data.objects if o.data == obj.data and o != obj]
    if others:
        raise XU._Refused(f"{obj.name} shares its {what} with {_some(others)}, which would change too: make it single "
                          f"user (Object > Relations > Make Single User > Object & Data)")


def _check_rig(context, arm) -> None:
    """Raise XU._Refused when this rig can't take an edit now."""
    if rig.baked(arm):
        raise XU._Refused(rig.baked_message(arm))
    # on any character: the Pose Editor has one session, and a commit makes it show the character it is for
    for o in (arm, *context.scene.objects):
        if o.type == "ARMATURE" and o.get(rig.PROP_EDITING):
            raise XU._Refused(f"Finish editing the pose of {o.name} in the Pose Editor first")
    if context.mode != "OBJECT":
        raise XU._Refused("Go back to Object Mode first")
    if context.view_layer.objects.get(arm.name) != arm or arm.hide_viewport:    # its bones move in Edit Mode
        raise XU._Refused(f"{arm.name} is hidden or excluded from this view layer: show it first")
    if _st(context).match_joints:
        _check_own_data(arm, "armature data")
        if any(pb.constraints.get(rig.CONTROLLED) is not None for pb in arm.pose.bones):
            raise XU._Refused(f"The joints of {arm.name} follow its Body Animation Controls, built for where the "
                              f"joints are now: Bake and Remove Controls first (or turn Match Joints off), and add "
                              f"them again after")


def _names(pairs, unit: str, most: int = 3) -> str:
    """'calf_l 3.10 cm, foot_l 2.05 cm' for the first `most` of (name, value) pairs."""
    return ", ".join(f"{n} {v:.2f} {unit}" if unit == "cm" else f"{n} {v:.0f}{unit}" for n, v in pairs[:most])


def _some(names, most: int = 3) -> str:
    """The first `most` of several names, and how many more there are."""
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _warnings(arm, fit, turned, reach: float, cm_per_unit: float) -> list[str]:
    """What the user should know about an applied body: `reach` is how far (cm) the sculpt moved the neck's edge."""
    out = []
    if reach > 0:
        out.append(f"The edge of the neck stays on the head: the sculpt moved it by up to {reach:.2f} cm, and now fades "
                   f"out over the {round(XU._fade_cm(reach), 1):g} cm next to it")
    if fit is not None:
        pulled = sorted(((n, d * cm_per_unit) for n, d in fit.pulled if d * cm_per_unit > PULLED_CM),
                        key=lambda t: -t[1])
        if pulled:
            out.append(f"The joints of the torso, shoulders, hips, neck and head stay, and the shape moved around them "
                       f"({_names(pulled, 'cm')})")
        if fit.outside:
            out.append(f"Joints outside the body's skin stay where they are: {_some(fit.outside)}")
        if turned:
            out.append(f"A limb that turns keeps its joint orientations, so it bends a little off its new line "
                       f"({_names(turned, '°')})")
    bound = [o for o in arm.children if o.type == "MESH" and rig.PROP_BOUND in o]
    ringed = [o.name for o in bound if rings._link(o) is not None]
    nails = [o.name for o in bound if nail_maker.PROP in o and o.name not in ringed]
    clothes = [o.name for o in bound if o.name not in ringed and o.name not in nails]
    if clothes:
        out.append(f"What is bound to the body keeps its shape ({_some(clothes)}): fit it, then use Bind to Body and "
                   f"the Penetration Report")
    if ringed:
        out.append(f"Rings keep their size and place ({_some(ringed)}): select them and click Refit in Ring Fit")
    if nails:
        out.append(f"Nails keep their shape and place ({_some(nails)}): click Make Nails again")
    return out


def apply_body(op, context, arm, whole: bool = False) -> set:
    """Store the body's LOD 0 mesh (its Basis) in the body DNA, with its lower LODs (Update Lower LODs) and its joints
    (Match Joints). The edit is measured from the DNA in use. The neck's open edge stays, positions and normals, and
    an edit that reaches it fades out next to it, on the mesh too. All or nothing: if anything fails before the working
    copy is written, the DNA, the meshes and the bones are given back. Raises XU._Refused, changing nothing, when the
    body can't take it.
    `whole`: the Basis is a whole new shape (Body From Mesh), not a sculpt of the DNA's: the fade next to the neck is
    measured on it, and it is new only if it differs from the DNA once the neck is held, so the same shape gives the
    same DNA however often it is applied. Nothing to apply then returns CANCELLED without a report."""
    st = _st(context)
    _check_rig(context, arm)
    old_dna = pose_ui.working_dna(arm, "body")
    mi, *lower = _skins(old_dna) or [-1]
    obj = _body_mesh(arm, old_dna, mi, skin=True) if mi >= 0 else None
    if obj is None:
        raise XU._Refused(f"{arm.name} has no assembled LOD 0 body mesh")
    lower = lower if st.transfer_lods else []
    objects = {mi: obj, **{k: _body_mesh(arm, old_dna, k) for k in lower}}

    space, cm_per_unit = rig.character_space(arm, old_dna), XU._cm_per_unit(old_dna)
    cm, still = 1.0 / cm_per_unit, XU.NEUTRAL_TOL_CM / cm_per_unit
    mesh, basis = old_dna.meshes[mi], XU._basis_coords(obj)
    old = mesh.positions.astype(np.float64)
    shown = pose_ui.dna_positions(space, mesh.positions, XU._to_dna(space, basis), basis).astype(np.float64)
    edge = B.neck_edge(old_dna, mesh)
    reach = float(np.linalg.norm(shown[edge] - old[edge], axis=1).max()) if len(edge) else 0.0
    reach = reach * cm_per_unit if reach > still else 0.0
    new = XU._hold(shown if whole else old, shown, edge, old[edge], cm_per_unit)
    moves = new - old
    if np.abs((new if whole else shown) - old).max() < still:
        if not whole:
            st.status = f"The shape of {obj.name} has not changed"
            op.report({"INFO"}, st.status + " (its Basis is read, not its other shape keys nor its modifiers)")
        return {"CANCELLED"}

    for k in lower:
        o = objects[k]
        if o is not None and np.abs(XU._to_dna(space, XU._basis_coords(o)) - old_dna.meshes[k].positions).max() >= still:
            raise XU._Refused(f"{o.name} was reshaped on its own, and Update Lower LODs would replace its shape: undo "
                              f"that, or turn Update Lower LODs off")
    dna = copy.deepcopy(old_dna)                # the working DNA changes only when the working copy is written
    N.follow_mesh(dna.meshes[mi], new, still=edge)
    for k in lower:
        low = old_dna.meshes[k]
        rest, low_edge = low.positions.astype(np.float64), B.neck_edge(old_dna, low)
        to = XU._hold(rest, rest + B.carry_to(mesh, low, moves), low_edge, rest[low_edge], cm_per_unit)
        N.follow_mesh(dna.meshes[k], to, still=low_edge)
    fit, turned, top = None, [], []
    if st.match_joints:
        fit = B.fit_joints(old_dna, mi, moves, cm)
    if fit is not None:
        fit.moves[np.linalg.norm(fit.moves, axis=1) < still] = 0.0
        X.apply_joint_moves(dna, fit.moves)
        turned = B.turned(old_dna, fit.moves, TURNED_DEGREES)
        far = np.linalg.norm(fit.moves, axis=1) * cm_per_unit
        ends = [(n, far[j]) for j, n in enumerate(dna.definition.joint_names) if B.is_main(n) and far[j] >= 0.01]
        ends = [t for t in ends if B.base_name(t[0]) in B.LIMBS.values()] or ends           # else fingers, toes
        top = sorted(ends, key=lambda t: -t[1])

    msg = [f"shape moved up to {np.linalg.norm(moves, axis=1).max() * cm_per_unit:.2f} cm"]
    if st.transfer_lods:
        msg.append(f"{len(lower)} lower LODs updated")
    if fit is not None:
        msg.append(f"{int(np.any(fit.moves, axis=1).sum())} joints moved" + (f" ({_names(top, 'cm')})" if top else ""))
    pose = context.scene.mfb_pose
    before, bones, saved = XU._Geometry([o for o in objects.values() if o is not None]), [], pose_ui.commits
    shown_in_pose = pose.armature, pose.kind
    try:
        for k, o in objects.items():            # the scene shows what the DNA gets, as assembling it would
            moved = np.any(dna.meshes[k].positions != old_dna.meshes[k].positions, axis=1)
            if o is not None and (moved.any() or k == mi):
                XU._set_basis(o, XU._to_blender(space, dna.meshes[k].positions))
        if fit is not None:
            XU._move_bones(arm, dna, space, fit.moves, bones)
        pose.armature, pose.kind = arm, "body"
        pose_ui.replace_dna(arm, "body", dna)
        pose_ui.commit(context, "Applied body: " + ", ".join(msg))     # a new working copy: undo gives the DNA back
    except BaseException as exc:
        if pose_ui.commits != saved:
            raise RuntimeError(f"The body was saved to the working copy, then this failed: {exc!r}") from exc
        XU._undo([lambda: pose_ui.replace_dna(arm, "body", old_dna),
                  lambda: rig.forget(arm, "body"),
                  before.restore,
                  bones and (lambda: XU._put_bones(arm, bones)),
                  lambda: (setattr(pose, "kind", shown_in_pose[1]), setattr(pose, "armature", shown_in_pose[0]))])
        raise
    XU._refresh_normals(op, dna, space, objects)
    st.status = "Applied body: " + ", ".join(msg)
    op.report({"INFO"}, st.status)
    if st.match_joints and fit is None:
        op.report({"WARNING"}, "The joints were left where they are: they don't have the names of a MetaHuman body's")
    for text in _warnings(arm, fit, turned, reach, cm_per_unit):
        op.report({"WARNING"}, text)
    return {"FINISHED"}


def body_from_mesh(op, context, arm) -> set:
    """Make the picked mesh (st.source_mesh) the body's shape: it becomes the Basis of the body's LOD 0 mesh (the other
    shape keys keep their offsets from it), then Apply Body runs. The mesh needs the body's LOD 0 vertex count and
    order, and is read as it shows (modifiers and shape keys applied), in world space: it must be in the view layer
    and evaluated there. Apply Body takes it as a whole new shape (`whole`): the same mesh gives the same DNA, however
    often it is applied. When the DNA already has what it gives, nothing is written and the body shows the DNA's shape
    (the Basis is left exactly as it was if it showed that already). If Apply Body refuses it or fails before the
    working copy is written, the Basis is given back too. Raises XU._Refused, changing nothing, when the mesh or the
    body can't take it."""
    st = _st(context)
    _check_rig(context, arm)
    dna = pose_ui.working_dna(arm, "body")
    mi = (_skins(dna) or [-1])[0]
    obj = _body_mesh(arm, dna, mi, skin=True) if mi >= 0 else None
    if obj is None:
        raise XU._Refused(f"{arm.name} has no assembled LOD 0 body mesh")
    src = st.source_mesh
    if src is None or src.type != "MESH":
        raise XU._Refused("Pick a mesh with the body's LOD 0 topology, in the field next to Body From Mesh")
    if src == obj or src.data == obj.data:
        raise XU._Refused(f"{src.name} is {arm.name}'s own body: pick a copy or another mesh")
    hidden = fit_report.not_shown(context, src)     # it would keep its last placement, without its modifiers
    if hidden:
        raise XU._Refused(hidden)
    co = XU._evaluated_coords(context, src)
    n = len(dna.meshes[mi].positions)
    if len(co) != n:
        raise XU._Refused(f"{src.name} has {len(co)} vertices, the body of {arm.name} {n}: it needs the body's LOD 0 "
                          f"topology, in the same vertex order")
    bare = set()
    if XU._reordered(src.name, dna.meshes[mi], XU._evaluated_topology(context, src)[1], bare):
        raise XU._Refused(f"The faces of {src.name} suggest another vertex order than the body of {arm.name}: start "
                          f"again from a copy of the body, and keep its vertex order")
    # the body mesh has its points in its armature's space (_body_mesh), whose transform the view layer keeps up to date
    if abs(np.linalg.det(np.array(arm.matrix_world.to_3x3()))) < 1e-12:
        raise XU._Refused(f"{arm.name} has a scale of 0 on an axis, its own or a parent's: give it another scale "
                          f"first")
    local = XU._local(arm, XU._world(src, co))
    space = rig.character_space(arm, dna)
    before, saved, was = XU._Geometry([obj]), pose_ui.commits, XU._to_dna(space, XU._basis_coords(obj))
    try:
        XU._set_basis(obj, local)
        done = apply_body(op, context, arm, whole=True)
        if done == {"CANCELLED"}:               # the DNA has what the mesh gives: the body shows it
            if np.abs(was - dna.meshes[mi].positions).max() >= XU.NEUTRAL_TOL_CM / XU._cm_per_unit(dna):
                XU._set_basis(obj, XU._to_blender(space, dna.meshes[mi].positions))
                st.status = f"{obj.name} has the shape of {src.name}, which the DNA already had"
                done = {"FINISHED"}
            else:
                before.restore()
                st.status = f"The body DNA already has the shape of {src.name}: nothing to apply"
            op.report({"INFO"}, st.status)
    except BaseException:
        if pose_ui.commits == saved:            # nothing written: the body is given back as it was before the mesh
            before.restore()
        raise
    if done == {"FINISHED"}:
        XU._warn_unchecked(op, bare)
    return done


class MFB_OT_body_apply(bpy.types.Operator):
    """Store the reshaped body (its LOD 0 mesh) in the character's body DNA, move the joints of the arms, hands, legs
    and feet with it and update the lower LODs"""
    bl_idname = "mfb.body_apply"
    bl_label = "Apply Body"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return body_rig(context) is not None

    def execute(self, context):
        try:
            return apply_body(self, context, body_rig(context))
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MFB_OT_body_from_mesh(bpy.types.Operator):
    """Make the picked mesh the body's shape: it replaces the Basis of the body's LOD 0 mesh, then Apply Body runs.
    It needs the body's LOD 0 vertex count and order, and is read as it shows, in world space"""
    bl_idname = "mfb.body_from_mesh"
    bl_label = "Body From Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return body_rig(context) is not None

    def execute(self, context):
        try:
            return body_from_mesh(self, context, body_rig(context))
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MFB_PT_body(bpy.types.Panel):
    bl_label = "Body Shape"
    bl_idname = "MFB_PT_body"
    bl_ui_units_x = 18          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, arm = _st(context), body_rig(context)
        layout = self.layout
        layout.prop(st, "armature", text="")
        if arm is None:
            layout.label(text="Pick a character assembled with a body and its Body Rig")
            return
        if st.armature is None:
            layout.label(text=arm.name, icon="OUTLINER_OB_ARMATURE")
        layout.label(text="Edit or sculpt the body's LOD 0 mesh, then:")
        col = layout.column(align=True)
        col.prop(st, "match_joints")
        col.prop(st, "transfer_lods")
        layout.operator("mfb.body_apply", icon="CHECKMARK")
        row = layout.row(align=True)
        row.prop(st, "source_mesh", text="")
        row.operator("mfb.body_from_mesh", icon="MESH_DATA")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_BodyState, MFB_OT_body_apply, MFB_OT_body_from_mesh, MFB_PT_body)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_body = PointerProperty(type=MFB_BodyState)


def unregister():
    del bpy.types.Scene.mfb_body
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

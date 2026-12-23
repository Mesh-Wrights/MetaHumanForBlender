"""Hand Corrective Poses (#170): a Pose Editor panel that adds the hand poses the MetaHuman body has no corrective
for, and fits a pose's helper joints to a sculpt.

Add Hand Poses puts finger spread, thumb across the palm and wrist side-bend poses on the body's solvers (core.
hand_correctives works them out from the skeleton), with nothing driven yet. With a pose being edited (Edit
Selected), Sculpt Hand copies the posed body to sculpt; Fit Helper Joints finds the helper joint moves that bring the
skin closest to the sculpt and stores them as the pose's driven joints, as Update does. Mirror to Other Hand copies
the pose through the joints' rest frames. Every edit goes through the Pose Editor's working copy, so undo gives the
DNA back too.
"""
from __future__ import annotations

import time

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, PointerProperty, StringProperty

from ..core import dna_edit as E
from ..core import hand_correctives as H
from . import body_ui, rig
from . import expression_ui as XU
from . import meshio as MIO
from . import penetration
from . import pose_ui as P

PROP_SCULPT_POSE = "mfb_hand_sculpt_pose"      # sculpt mesh: the pose it was made in
PROP_SCULPT_RIG = "mfb_hand_sculpt_rig"        # sculpt mesh: the armature it was made for
MIN_WEIGHT = 0.05           # a helper joint is fitted when a sculpted vertex follows it by this much at least
MOVED_CM = 0.001            # a vertex the sculpt moved by less (10 micrometres) didn't move


class MFB_HandState(bpy.types.PropertyGroup):
    spread: BoolProperty(name="Finger Spread", default=True,
                         description="Index, ring and little finger turned away from the middle finger")
    thumb: BoolProperty(name="Thumb Across", default=True,
                        description="The thumb turned across the palm, toward the little finger")
    wrist: BoolProperty(name="Wrist Side-Bend", default=True,
                        description="The hand bent sideways at the wrist, toward the thumb and toward the little finger")
    left: BoolProperty(name="Left", default=True)
    right: BoolProperty(name="Right", default=True)
    spread_angle: FloatProperty(name="Spread", default=H.DEFAULT_ANGLES["SPREAD"], min=5.0, max=45.0,
                                description="How far each finger spreads, in degrees")
    thumb_angle: FloatProperty(name="Thumb Across", default=H.DEFAULT_ANGLES["THUMB"], min=10.0, max=80.0,
                               description="How far the thumb turns across the palm, in degrees")
    wrist_thumb_angle: FloatProperty(name="Wrist to Thumb", default=H.DEFAULT_ANGLES["WRIST_THUMB"], min=5.0,
                                     max=45.0, description="How far the hand bends toward the thumb, in degrees")
    wrist_pinky_angle: FloatProperty(name="Wrist to Little Finger", default=H.DEFAULT_ANGLES["WRIST_PINKY"], min=5.0,
                                     max=60.0, description="How far the hand bends toward the little finger, in "
                                                           "degrees")
    fit_location: BoolProperty(name="Location", default=True, description="Fit where the helper joints move")
    fit_rotation: BoolProperty(name="Rotation", default=True, description="Fit how the helper joints turn")
    fit_scale: BoolProperty(name="Scale", default=True, description="Fit how the helper joints scale")
    max_move: FloatProperty(name="Most a Joint Moves (cm)", default=3.0, min=0.01, max=20.0,
                            description="In centimetres, from its rest place: a joint never goes further to fix a "
                                        "few vertices")
    max_turn: FloatProperty(name="Most a Joint Turns (°)", default=45.0, min=1.0, max=120.0,
                            description="In degrees, from its rest rotation")
    max_scale: FloatProperty(name="Most a Joint Scales", default=0.5, min=0.01, max=0.9,
                             description="How far its scale may go from 1, either way")
    stiffness: FloatProperty(name="Stiffness", default=0.01, min=0.0, max=1.0,
                             description="How strongly each joint stays where it was: 0 follows the sculpt as closely "
                                         "as it can, higher keeps the joints calmer")
    driven_only: BoolProperty(name="Driven Joints Only", default=False,
                              description="Fit only the joints listed under RBF Driven Joints. Off: every helper "
                                          "joint (the body's corrective joints) the sculpted skin follows")
    status: StringProperty()


def _hs(context) -> MFB_HandState:
    return context.scene.mfb_hand_correctives


class _Refused(Exception):
    """An edit that can't be made; nothing was changed."""


def _body_only(st) -> None:
    if st.kind != "body":
        raise _Refused("Hand poses are on the body: set the Pose Editor's rig to Body")


def _editing(st, arm):
    """The pose being edited (Edit Selected), or refused."""
    if not (st.editing and arm.get(rig.PROP_EDITING) == "body") or not st.poses:
        raise _Refused("Pick the pose and click Edit Selected first")
    return st.poses[st.pose_index]


def _body(arm, dna):
    """(LOD 0 body object, its DNA mesh index), or refused (body_ui's checks: one body, where its armature is, its
    topology)."""
    skins = body_ui._skins(dna)
    if not skins:
        raise _Refused(f"{arm.name}'s body DNA has no LOD 0 skin mesh")
    try:
        obj = body_ui._body_mesh(arm, dna, skins[0], skin=True)
    except XU._Refused as exc:
        raise _Refused(str(exc)) from exc
    if obj is None:
        raise _Refused(f"{arm.name} has no LOD 0 body mesh: assemble the character with its body")
    return obj, skins[0]


def _coords(context, obj) -> np.ndarray:
    """The body's points as it shows, one per vertex, or refused when a modifier adds or removes some."""
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = MIO.positions(me, np.float64)
    finally:
        ev.to_mesh_clear()
    if len(co) != len(obj.data.vertices):
        mods = [m.name for m in obj.modifiers if m.show_viewport and m.type not in penetration.DEFORM_ONLY]
        raise _Refused(f"{obj.name} shows {len(co)} points and has {len(obj.data.vertices)}: turn off "
                       f"{' and '.join(mods) or 'the modifiers that change its vertices'} in the viewport first "
                       f"(Modifier Properties, the monitor icon)")
    return co


def _sculpts(context, arm) -> list:
    return [o for o in context.scene.objects if o.type == "MESH" and o.get(PROP_SCULPT_RIG) == arm]


def _pick_sculpt(context, arm, pose: str):
    """The sculpt mesh made in `pose` for this armature: the active object if it is one, else the only one."""
    mine = [o for o in _sculpts(context, arm) if o.get(PROP_SCULPT_POSE) == pose]
    if context.active_object in mine:
        return context.active_object
    if len(mine) == 1:
        return mine[0]
    if not mine:
        other = [o.name for o in _sculpts(context, arm)]
        raise _Refused(f"No sculpt mesh for {pose}: click Sculpt Hand first" +
                       (f" ({', '.join(other[:3])} {'was' if len(other) == 1 else 'were'} made in another pose)"
                        if other else ""))
    raise _Refused(f"{len(mine)} sculpt meshes for {pose}: make the one to fit the active object")


def _bone_values(pb) -> np.ndarray:
    """A pose bone's location, Euler rotation (XYZ, radians) and scale."""
    rot = pb.rotation_euler if pb.rotation_mode == "XYZ" else \
        H.matrix_euler(np.array(pb.matrix_basis.to_quaternion().to_matrix()))
    return np.array([*pb.location, *rot, *pb.scale], np.float64)


def _set_bone_values(pb, v) -> None:
    if pb.rotation_mode != "XYZ":
        pb.rotation_mode = "XYZ"
    pb.location, pb.rotation_euler, pb.scale = tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])


# --------------------------------------------------------------------------- operators


class _HandOp(P._PoseOp):
    """A Pose Editor edit: the working DNA all or nothing, refused on a baked character (P._PoseOp wraps each
    subclass's own execute). A refusal comes before any change, and says why."""

    def refusing(self, context):
        try:
            return self.run(context, *self.ctx(context))
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            _hs(context).status = str(exc)
            return {"CANCELLED"}


class MFB_OT_hand_add(_HandOp):
    """Add finger spread, thumb across and wrist side-bend poses to the body's solvers, with nothing driven yet"""
    bl_idname = "mfb.hand_add_poses"
    bl_label = "Add Hand Poses"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        hs = _hs(context)
        col = self.layout.column(align=True)
        col.prop(hs, "spread"); col.prop(hs, "thumb"); col.prop(hs, "wrist")
        row = self.layout.row(align=True)
        row.prop(hs, "left", toggle=True); row.prop(hs, "right", toggle=True)
        col = self.layout.column(align=True)
        col.label(text="Angles (degrees)")
        col.prop(hs, "spread_angle"); col.prop(hs, "thumb_angle")
        col.prop(hs, "wrist_thumb_angle"); col.prop(hs, "wrist_pinky_angle")

    def execute(self, context):
        return self.refusing(context)

    def run(self, context, st, arm, dna):
        _body_only(st)
        hs = _hs(context)
        kinds = [k for k, on in (("SPREAD", hs.spread), ("THUMB", hs.thumb), ("WRIST", hs.wrist)) if on]
        sides = [s for s, on in (("l", hs.left), ("r", hs.right)) if on]
        if not kinds or not sides:
            raise _Refused("Tick at least one pose and one hand")
        plan = H.hand_poses(dna, kinds, sides, {"SPREAD": hs.spread_angle, "THUMB": hs.thumb_angle,
                                                "WRIST_THUMB": hs.wrist_thumb_angle,
                                                "WRIST_PINKY": hs.wrist_pinky_angle})
        if not plan.poses:
            raise _Refused("No pose to add: " + "; ".join(plan.skipped))
        made = []
        for p in plan.poses:
            if p.solver not in [s.name for s in dna.rbf.solvers]:
                E.add_solver(dna, p.solver, [p.driver], **H.NEW_SOLVER, twist_axis=H.length_axis(dna, p.driver))
                P.log(context, "INFO", f"New solver {p.solver} for {p.driver}")
            E.add_pose(dna, E.solver_index(dna, p.solver), p.name, p.target)
            made.append(p.name)
        P.commit(context, f"Added {len(made)} hand poses: {', '.join(made)}")
        for why in plan.skipped:
            P.log(context, "WARNING", f"Not added: {why}")
        first = plan.poses[0]
        st.solver_index = [s.name for s in st.solvers].index(first.solver)
        st.pose_index = [p.name for p in st.poses].index(first.name)
        hs.status = f"Added {len(made)} poses" + (f", {len(plan.skipped)} not (see the log)" if plan.skipped else "")
        self.report({"INFO"}, hs.status)
        return {"FINISHED"}


class MFB_OT_hand_sculpt(_HandOp):
    """Copy the body as the pose being edited shapes it, to sculpt the hand as it should look in that pose"""
    bl_idname = "mfb.hand_sculpt"
    bl_label = "Sculpt Hand"

    def execute(self, context):
        return self.refusing(context)

    def run(self, context, st, arm, dna):
        _body_only(st)
        pose = _editing(st, arm)
        body, _ = _body(arm, dna)
        co = _coords(context, body)
        me = body.data.copy()
        name = f"SCULPT_{pose.name}"
        sculpt = bpy.data.objects.new(name, me)
        if me.shape_keys:
            sculpt.shape_key_clear()
        MIO.set_positions(sculpt.data, co.astype(np.float32))
        sculpt.data.update()
        sculpt.matrix_world = body.matrix_world.copy()       # over the body: Fit reads it in the body's space
        sculpt[PROP_SCULPT_POSE] = pose.name
        sculpt[PROP_SCULPT_RIG] = arm
        context.scene.collection.objects.link(sculpt)
        body.hide_set(True)
        msg = f"Made {sculpt.name}: sculpt the hand on it, then click Fit Helper Joints"
        P.log(context, "INFO", msg)
        _hs(context).status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MFB_OT_hand_fit(_HandOp):
    """Find the helper joint moves that best match the sculpt, and store them as the pose's driven joints"""
    bl_idname = "mfb.hand_fit"
    bl_label = "Fit Helper Joints"

    def execute(self, context):
        return self.refusing(context)

    def run(self, context, st, arm, dna):
        _body_only(st)
        hs = _hs(context)
        pose = _editing(st, arm)
        if context.mode not in ("OBJECT", "POSE"):
            raise _Refused("Go back to Object Mode first: Blender keeps the sculpt to itself until then")
        sculpt = _pick_sculpt(context, arm, pose.name)
        body, k = _body(arm, dna)
        mesh = dna.meshes[k]
        if len(sculpt.data.vertices) != len(mesh.positions):
            raise _Refused(f"{sculpt.name} has {len(sculpt.data.vertices)} vertices and the body "
                           f"{len(mesh.positions)}: make a new one with Sculpt Hand")
        started = time.perf_counter()
        to_body = np.array(body.matrix_world.inverted() @ sculpt.matrix_world)
        target = MIO.positions(sculpt.data, np.float64) @ to_body[:3, :3].T + to_body[:3, 3]
        posed = _coords(context, body)
        cm = 0.01 if rig.assembled_in_metres(arm, dna) else 1.0          # scene units per centimetre
        moved = np.linalg.norm(target - posed, axis=1) > MOVED_CM * cm
        if not moved.any():
            raise _Refused(f"{sculpt.name} is the body as it is: sculpt the hand on it first")

        names = dna.definition.joint_names
        control = E.pose_control(dna, pose.index, create=False)
        column = E.joint_column(dna, control) if control >= 0 else {}
        if hs.driven_only:
            candidates = set(column)
        else:
            candidates = H.helper_joints(dna) | set(column)
        candidates = {j for j in candidates if names[j] in arm.pose.bones}
        # skin weights, normalized, on the candidates
        rows, cols, vals = [], [], []
        for v, (w, js) in enumerate(zip(mesh.skin_weights, mesh.skin_joints)):
            w = np.asarray(w, np.float64)
            total = w.sum()
            if total <= 0:
                continue
            for wv, j in zip(w, js):
                if int(j) in candidates and wv > 0:
                    rows.append(v); cols.append(int(j)); vals.append(wv / total)
        rows, cols, vals = np.array(rows, np.intp), np.array(cols, np.intp), np.array(vals)
        on_moved = moved[rows] & (vals >= MIN_WEIGHT) if len(rows) else np.zeros(0, bool)
        helpers = sorted(set(cols[on_moved].tolist()))
        if not helpers:
            raise _Refused("No helper joint follows the skin the sculpt moved" +
                           (": add the joints to RBF Driven Joints, or untick Driven Joints Only"
                            if hs.driven_only else ""))
        hpos = {j: h for h, j in enumerate(helpers)}
        keep = np.isin(cols, helpers)
        verts = np.unique(rows[keep])
        vpos = np.full(len(posed), -1, np.intp); vpos[verts] = np.arange(len(verts))
        W = np.zeros((len(verts), len(helpers)))
        W[vpos[rows[keep]], [hpos[int(j)] for j in cols[keep]]] = vals[keep]
        rest = MIO.basis_positions(body.data).astype(np.float64)[verts]
        pbs = [arm.pose.bones[names[j]] for j in helpers]
        frames = np.array([np.array(pb.matrix @ pb.matrix_basis.inverted()) for pb in pbs])
        rest_inv = np.array([np.array(pb.bone.matrix_local.inverted()) for pb in pbs])
        local = np.einsum("hij,pj->phi", rest_inv[:, :3, :3], rest) + rest_inv[None, :, :3, 3]
        start = np.array([_bone_values(pb) for pb in pbs])
        res = H.fit_helpers(posed[verts], target[verts], W, frames, local, start, max_move=hs.max_move * cm,
                            max_angle=np.radians(hs.max_turn), max_scale=hs.max_scale, stiffness=hs.stiffness,
                            channels=(hs.fit_location, hs.fit_rotation, hs.fit_scale), moved=moved[verts])
        before = [(pb, _bone_values(pb)) for pb in pbs]
        try:
            for pb, v in zip(pbs, res.params):
                _set_bone_values(pb, v)
            context.view_layer.update()
            now = _coords(context, body)
            for pb, j in zip(pbs, helpers):
                column[j] = P.bone_delta(arm, "body", names[j])
            E.set_joint_column(dna, E.pose_control(dna, pose.index), column)
            err = np.linalg.norm(now[moved] - target[moved], axis=1) / cm * 10.0      # mm
            was = np.linalg.norm(posed[moved] - target[moved], axis=1) / cm * 10.0
            msg = (f"Fitted {len(helpers)} helper joints of {pose.name} to {sculpt.name}: the sculpted skin is "
                   f"{np.sqrt(np.mean(err ** 2)):.2f} mm from it on average, at most {err.max():.2f} mm "
                   f"(was {np.sqrt(np.mean(was ** 2)):.2f} and {was.max():.2f})")
            P.commit(context, msg)
        except BaseException:
            for pb, v in before:
                _set_bone_values(pb, v)
            raise
        if res.limited:
            P.log(context, "WARNING", f"A limit held back {len(res.limited)} joints "
                                      f"({', '.join(names[helpers[h]] for h in res.limited[:5])}): raise Most a Joint "
                                      f"Moves, Turns or Scales to let them follow the sculpt further")
        sculpt.hide_set(True)
        body.hide_set(False)
        hs.status = msg
        self.report({"INFO"}, f"{msg} in {time.perf_counter() - started:.1f} s")
        return {"FINISHED"}


class MFB_OT_hand_mirror(_HandOp):
    """Copy the selected pose to the other hand: the driver's target and every driven joint, mirrored through the
    joints' rest frames"""
    bl_idname = "mfb.hand_mirror"
    bl_label = "Mirror to Other Hand"

    def execute(self, context):
        return self.refusing(context)

    def run(self, context, st, arm, dna):
        _body_only(st)
        if not st.poses:
            raise _Refused("Pick a pose first")
        si = st.solver_index
        pose = st.poses[st.pose_index]
        src = dna.rbf.solvers[si]
        names = dna.definition.joint_names
        other_pose, other_solver = E.mirror_name(pose.name), E.mirror_name(src.name)
        drivers = E.solver_drivers(dna, si)
        if other_pose == pose.name or other_solver == src.name:
            raise _Refused(f"{pose.name} has no left/right marker to mirror")
        missing = [E.mirror_name(j) for j in drivers if E.mirror_name(j) not in names]
        if missing:
            raise _Refused(f"The body has no {', '.join(missing)} to mirror onto")
        frames = H.world_frames(dna)
        k = list(src.pose_indices).index(pose.index)
        target = E.solver_targets(dna, si)[k].reshape(-1, 4)
        target = np.concatenate([H.mirror_target(dna, j, E.mirror_name(j), q, frames)
                                 for j, q in zip(drivers, target)]).astype(np.float32)
        control = E.pose_control(dna, pose.index, create=False)
        deltas, lost = {}, []
        for j, d in (E.joint_column(dna, control) if control >= 0 else {}).items():
            other = E.mirror_name(names[j])
            if other in names and other != names[j]:
                deltas[names.index(other)] = H.mirror_delta(dna, names[j], other, d, frames).astype(np.float32)
            else:
                lost.append(names[j])
        if other_solver not in [s.name for s in dna.rbf.solvers]:
            E.add_solver(dna, other_solver, [E.mirror_name(j) for j in drivers], solver_type=src.solver_type,
                         distance_method=src.distance_method, function_type=src.function_type, radius=src.radius,
                         automatic_radius=src.automatic_radius, weight_threshold=src.weight_threshold,
                         normalize_method=src.normalize_method, twist_axis=src.twist_axis)
        existing = [p.name for p in dna.rbf.poses]
        if other_pose in existing:
            E.remove_pose(dna, existing.index(other_pose))
        scale = dna.rbf.poses[[p.name for p in dna.rbf.poses].index(pose.name)].scale
        E.add_pose(dna, E.solver_index(dna, other_solver), other_pose, target, deltas, scale=scale)
        P.commit(context, f"Mirrored {pose.name} to {other_pose} on {other_solver} ({len(deltas)} driven joints)")
        if lost:
            P.log(context, "WARNING", f"Not mirrored, no joint on the other side: {', '.join(lost[:5])}")
        _hs(context).status = f"Mirrored to {other_pose}"
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI


class MFB_PT_pose_hands(bpy.types.Panel):
    bl_label = "Hand Corrective Poses"
    bl_idname = "MFB_PT_pose_hands"
    bl_parent_id = "MFB_PT_pose"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, hs = P._state(context), _hs(context)
        layout = self.layout
        if st.kind != "body" or not st.solvers:
            layout.label(text="Pick Body and click Unpack RigLogic above")
            return
        layout.operator("mfb.hand_add_poses", icon="ADD")
        pose = st.poses[st.pose_index].name if st.poses else ""
        box = layout.box()
        box.label(text=f"Pose: {pose or '(none)'}", icon="POSE_HLT")
        editing = st.editing and P._arm(context) is not None and P._arm(context).get(rig.PROP_EDITING) == "body"
        if not editing:
            box.label(text="Click Edit Selected, then sculpt the hand")
        row = box.row(align=True)
        row.enabled = editing
        row.operator("mfb.hand_sculpt", icon="SCULPTMODE_HLT")
        row.operator("mfb.hand_fit", icon="BONE_DATA")
        col = box.column(align=True)
        row = col.row(align=True)
        row.prop(hs, "fit_location", toggle=True); row.prop(hs, "fit_rotation", toggle=True)
        row.prop(hs, "fit_scale", toggle=True)
        col.prop(hs, "max_move"); col.prop(hs, "max_turn"); col.prop(hs, "max_scale"); col.prop(hs, "stiffness")
        col.prop(hs, "driven_only")
        layout.operator("mfb.hand_mirror", icon="MOD_MIRROR")
        if hs.status:
            layout.label(text=hs.status)


CLASSES = (MFB_HandState, MFB_OT_hand_add, MFB_OT_hand_sculpt, MFB_OT_hand_fit, MFB_OT_hand_mirror,
           MFB_PT_pose_hands)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hand_correctives = PointerProperty(type=MFB_HandState)


def unregister():
    del bpy.types.Scene.mfb_hand_correctives
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

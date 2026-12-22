"""Body Animation Controls: IK feet and hands, FK arms and legs, and a few body controls, to animate a MetaHuman's
body by hand (core.body_controls lays them out).

Add Animation Controls builds `<name>_controls`, an armature of its own parented to the character's, and gives each
of the body's segment joints a Copy Transforms constraint (rig.CONTROLLED) to the control bone it follows. The
character's skeleton, its bones' names and its DNA don't change, and neither does what Export to Unreal writes: the
controls are another armature, their shapes are meshes of no character, and the export's copy of the rig drops
every constraint.

On each frame, Blender first evaluates the controls (their keys, the IK, the FK/IK switches) and the joints'
constraints. Then the body's live rig (RigLogic) runs: it reads each controlled joint's rotation as the constraint
leaves it (rig.local_matrix), not the joint's channels, and writes only the twist and corrective joints, which no
control moves. Blender evaluates those once more, so the correctives see the final pose and nothing is written by
both.

Bake and Remove Controls keys the controlled joints on every frame of the range, as the controls move them, in the
character's own action, then removes the controls: the file is as it was before, with the motion in keys. Remove
Controls removes them without keys: the joints go back to their own channels and keys.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty, StringProperty
from mathutils import Matrix, Vector

from ..core import body_controls as C
from . import rig
from .build import FOLLOW
from .ctx import set_mode

PROP_CONTROLS = "mfb_body_controls"     # character armature: its controls armature
PROP_FOR = "mfb_controls_for"           # controls armature: the character armature it moves
PROP_SHAPES = "mfb_control_shapes"      # controls armature: the collection holding its controls' shapes
CONSTRAINT = rig.CONTROLLED
COLLECTIONS = ((C.BODY, "Body", True), (C.IK, "IK", True), (C.FK, "FK", True), (C.MCH, "Mechanism", False))
COLOURS = {"l": "THEME04", "r": "THEME01", "": "THEME09"}
LIMB_LABELS = {"arm_l": "Left Arm", "arm_r": "Right Arm", "leg_l": "Left Leg", "leg_r": "Right Leg"}
SAME = 1e-4             # a location within this share of the body's height of rest, or a scale within this of 1,
#                         isn't keyed: what the constraints and the IK leave there is rounding (1e-5)


class Refused(Exception):
    """The operation can't run as asked; nothing was changed."""


# --------------------------------------------------------------------------- whose controls


def has_body(obj) -> bool:
    """An armature with every segment joint of a MetaHuman body (core.body_controls.JOINTS)."""
    return obj is not None and obj.type == "ARMATURE" and not C.missing(obj.data.bones.keys())


def _leader(obj):
    """The body armature a head armature follows (separate skeletons, build.follow_bones), or None."""
    return next((c.target for pb in obj.pose.bones for c in pb.constraints
                 if c.type == "COPY_TRANSFORMS" and c.name.startswith(FOLLOW) and c.target is not None), None)


def resolve(obj):
    """The character armature an object belongs to: a controls armature's character, a character armature (with
    separate skeletons, the body's), or the armature a mesh is parented to."""
    if obj is None:
        return None
    owner = obj.get(PROP_FOR)
    if isinstance(owner, bpy.types.Object):
        return owner
    if obj.type == "MESH" and obj.parent is not None:
        obj = obj.parent
    if obj.type != "ARMATURE":
        return None
    if not has_body(obj) and obj.pose is not None:
        obj = _leader(obj) or obj
    return obj


def character(context, name: str = ""):
    """The armature named (by a script), else the one the active object belongs to (resolve)."""
    if name:
        return resolve(bpy.data.objects.get(name))
    return resolve(context.active_object)


def controls_of(arm):
    """The character's controls armature, or None."""
    ctrl = arm.get(PROP_CONTROLS) if arm is not None else None
    if isinstance(ctrl, bpy.types.Object) and ctrl.type == "ARMATURE" and ctrl.get(PROP_FOR) == arm:
        return ctrl
    return None


def followers(arm) -> list:
    """The character's pose bones that follow controls (their CONSTRAINT)."""
    return [pb for pb in arm.pose.bones if pb.constraints.get(CONSTRAINT) is not None]


def _size(arm) -> float:
    bones = arm.data.bones
    return (bones["head"].head_local - bones["root"].head_local).length if "head" in bones and "root" in bones else 1.0


def plan_for(arm) -> C.Rig:
    """The control rig of the character's skeleton at rest."""
    bones = arm.data.bones
    names = [b.name for b in bones]
    index = {n: i for i, n in enumerate(names)}
    parents = [index[b.parent.name] if b.parent else i for i, b in enumerate(bones)]
    rest = np.array([np.array(b.matrix_local) for b in bones], np.float64)
    return C.plan(names, parents, rest)


# --------------------------------------------------------------------------- add


def problem(arm, context) -> str:
    """Why the character can't get controls now, or ""."""
    if arm is None:
        return "Select a character assembled with a body: its armature, one of its meshes, or its controls"
    lacking = C.missing(arm.data.bones.keys()) if arm.type == "ARMATURE" else ["root"]
    if lacking:
        return (f"{arm.name} lacks {len(lacking)} joints of a MetaHuman body ({', '.join(lacking[:3])}): the controls "
                f"are for a character assembled with a body")
    if arm.library is not None or arm.override_library is not None or arm.data.library is not None:
        return f"{arm.name} is linked from another file: add the controls in that file"
    if context.scene.objects.get(arm.name) != arm:
        return f"{arm.name} isn't in the scene {context.scene.name}: add its controls from its own scene"
    ctrl = controls_of(arm)
    if ctrl is not None:
        return f"{arm.name} has its controls already ({ctrl.name})"
    held = followers(arm)
    if held:
        con = held[0].constraints[CONSTRAINT]
        other = con.target.name if con.target is not None else "a deleted armature"
        return f"The joints of {arm.name} follow the controls of {other}: click Remove Controls first"
    if rig.baked(arm):
        return rig.baked_message(arm)
    if arm.get(rig.PROP_EDITING):
        return f"Finish editing the pose in the Pose Editor first: it holds the {arm[rig.PROP_EDITING]} rig still"
    driven = set()
    for kind in ("body", "head"):
        rt = rig.cached_runtime(arm, kind)
        if rt is not None:
            driven |= {arm.pose.bones[i].name for i in rig.driven_bones(rt)}
    if driven & set(C.JOINTS):
        return f"The live rig of {arm.name} moves {sorted(driven & set(C.JOINTS))[0]}, which a control would move too"
    if context.mode not in ("OBJECT", "POSE"):
        return "Go back to Object Mode first"
    return ""


def _shape(name: str, shape, collection) -> bpy.types.Object:
    points, edges = shape
    me = bpy.data.meshes.new(name)
    me.from_pydata(points.tolist(), edges.tolist(), [])
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj


def _driver(owner, path: str, ctrl, prop: str) -> None:
    """Drive owner.path by the controls armature's custom property `prop`."""
    drv = owner.driver_add(path).driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.name = "ik"
    var.type = "SINGLE_PROP"
    var.targets[0].id = ctrl
    var.targets[0].data_path = f'["{prop}"]'


def _link(ctrl, arm, context):
    """Put the controls where the character is; in the scene's own collection when that doesn't show them (an
    excluded or hidden collection), so they can be posed."""
    home = arm.users_collection[0] if arm.users_collection else context.scene.collection
    home.objects.link(ctrl)
    if not ctrl.visible_get(view_layer=context.view_layer):
        home.objects.unlink(ctrl)
        home = context.scene.collection
        home.objects.link(ctrl)
    return home


def add(context, arm) -> bpy.types.Object:
    """Build the character's controls and make its segment joints follow them. Raises Refused (problem()) before
    anything changes; anything else that fails takes back what was made."""
    why = problem(arm, context)
    if why:
        raise Refused(why)
    plan = plan_for(arm)
    if context.object is not None and context.object.mode != "OBJECT":
        set_mode(context.object, "OBJECT")
    made = []
    try:
        data = bpy.data.armatures.new(f"{arm.name}_controls")
        made.append(data)
        ctrl = bpy.data.objects.new(data.name, data)
        made.append(ctrl)
        home = _link(ctrl, arm, context)
        ctrl.parent = arm
        ctrl.show_in_front = True
        ctrl[PROP_FOR] = arm
        for limb in C.LIMBS:
            prop = C.switch_name(limb)
            ctrl[prop] = 1.0
            ctrl.id_properties_ui(prop).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                                               description=f"{LIMB_LABELS[limb]}: 1 follows the IK controls, 0 the "
                                                           f"FK controls")
        shapes = bpy.data.collections.new(f"{ctrl.name}_shapes")
        made.append(shapes)
        home.children.link(shapes)
        shapes.hide_viewport = shapes.hide_render = True
        ctrl[PROP_SHAPES] = shapes

        vl = context.view_layer
        vl.objects.active = ctrl
        set_mode(ctrl, "EDIT")
        try:
            ebs = data.edit_bones
            for b in plan.bones.values():
                eb = ebs.new(b.name)
                eb.length = float(b.length)
                eb.matrix = Matrix(b.matrix.tolist())
                eb.use_deform = False
                if b.parent:
                    eb.parent = ebs[b.parent]
                    eb.use_connect = b.connect
        finally:
            set_mode(ctrl, "OBJECT")

        colls = {kind: data.collections.new(label) for kind, label, _ in COLLECTIONS}
        for kind, _, shown in COLLECTIONS:
            colls[kind].is_visible = shown
        pbs = ctrl.pose.bones
        for b in plan.bones.values():
            bone = data.bones[b.name]
            colls[b.kind].assign(bone)
            pb = pbs[b.name]
            pb.lock_scale = (True, True, True)
            if b.kind != C.MCH:
                bone.color.palette = COLOURS[b.side]
            if b.lock_location:
                pb.lock_location = (True, True, True)
            if b.lock_rotation:
                pb.lock_rotation = (True, True, True)
                pb.lock_rotation_w = True
            if b.shape is not None:
                obj = _shape(f"WGT_{ctrl.name}_{b.name}", b.shape, shapes)
                made.append(obj)
                pb.custom_shape = obj
                pb.use_custom_shape_bone_size = False
        for name, (control, share) in plan.spread.items():
            con = pbs[name].constraints.new("COPY_ROTATION")
            con.name = "Spread"
            con.target, con.subtarget = ctrl, control
            con.owner_space = con.target_space = "LOCAL"
            con.influence = share
        for name, source in plan.turn.items():
            con = pbs[name].constraints.new("COPY_ROTATION")
            con.name = "Turn"
            con.target, con.subtarget = ctrl, source
        for name, (fk, ik, switch) in plan.blend.items():
            for label, source in (("FK", fk), ("IK", ik)):
                con = pbs[name].constraints.new("COPY_TRANSFORMS")
                con.name = label
                con.target, con.subtarget = ctrl, source
            _driver(pbs[name].constraints["IK"], "influence", ctrl, switch)
        bones = data.bones
        for limb, (end, target, pole) in plan.ik.items():
            con = pbs[end].constraints.new("IK")
            con.target, con.subtarget = ctrl, target
            con.pole_target, con.pole_subtarget = ctrl, pole
            con.chain_count = 2
            con.use_stretch = False
            base, tip = bones[end].parent, bones[end]
            con.pole_angle = C.pole_angle(np.array(base.head_local), np.array(base.tail_local),
                                          np.array(base.matrix_local.col[0][:3]), np.array(tip.tail_local),
                                          np.array(bones[pole].head_local))
        for joint, source in plan.follow.items():
            con = arm.pose.bones[joint].constraints.new("COPY_TRANSFORMS")
            con.name = CONSTRAINT
            con.target, con.subtarget = ctrl, source
            made.append((arm.pose.bones[joint], con))
        arm[PROP_CONTROLS] = ctrl
    except BaseException:
        _take_back(made)
        raise
    for obj in context.selected_objects:
        obj.select_set(False)
    ctrl.select_set(True)
    context.view_layer.objects.active = ctrl
    set_mode(ctrl, "POSE")
    context.view_layer.update()
    return ctrl


def _take_back(made: list) -> None:
    for thing in reversed(made):
        try:
            if isinstance(thing, tuple):
                thing[0].constraints.remove(thing[1])
            elif isinstance(thing, bpy.types.Object):
                data = thing.data
                bpy.data.objects.remove(thing)
                if data is not None and data.users == 0:
                    (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)
            elif isinstance(thing, bpy.types.Collection):
                bpy.data.collections.remove(thing)
            elif isinstance(thing, bpy.types.Armature) and thing.users == 0:
                bpy.data.armatures.remove(thing)
        except ReferenceError:
            continue


# --------------------------------------------------------------------------- remove, bake


def remove(arm) -> int:
    """Remove the character's controls: the joints' constraints, the controls armature and its shapes. Returns how
    many joints followed them. Constraints to another character's controls (a copy of the character) go, that
    armature stays."""
    ctrl = controls_of(arm)
    count = 0
    for pb in followers(arm):
        pb.constraints.remove(pb.constraints[CONSTRAINT])
        count += 1
    if PROP_CONTROLS in arm:
        del arm[PROP_CONTROLS]
    if ctrl is None:
        return count
    if ctrl.mode != "OBJECT" and bpy.context.view_layer.objects.get(ctrl.name) == ctrl:
        set_mode(ctrl, "OBJECT")
    shapes = ctrl.get(PROP_SHAPES)
    used = {pb.custom_shape for pb in ctrl.pose.bones if pb.custom_shape is not None}
    data = ctrl.data
    bpy.data.objects.remove(ctrl)
    if data.users == 0:
        bpy.data.armatures.remove(data)
    if isinstance(shapes, bpy.types.Collection):
        for obj in [o for o in shapes.objects if o in used]:
            me = obj.data
            bpy.data.objects.remove(obj)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
        if not shapes.all_objects and not shapes.children:
            bpy.data.collections.remove(shapes)
    return count


def problem_bake(arm, scene, start: int, end: int) -> str:
    if arm is None or not followers(arm):
        return f"{arm.name if arm else 'The character'} has no controls to bake"
    if end < start:
        return f"The frame range ends ({end}) before it starts ({start})"
    ad = arm.animation_data
    if ad is not None and ad.use_tweak_mode:
        return f"{arm.name} is in NLA tweak mode: leave it (Tab in the NLA editor), then bake again"
    if ad is not None and ad.action is not None and ad.action.library is not None:
        return f"{arm.name}'s action {ad.action.name} is linked from another file: its keys can't change here"
    if arm.library is not None or arm.override_library is not None:
        return f"{arm.name} is linked from another file"
    if scene.objects.get(arm.name) != arm:
        return f"{arm.name} isn't in the scene {scene.name}: bake it from its own scene, whose frames it plays"
    return ""


def _channels(pb, rows: np.ndarray) -> dict:
    """{data path: (F, k) values} of a joint's local matrices (F, 4, 4), in its rotation mode, the rotation kept
    continuous from frame to frame."""
    locs, rots, scales = [], [], []
    prev_q, prev_e = None, None
    mode = pb.rotation_mode
    for m in rows:
        loc, q, scale = Matrix(m.tolist()).decompose()
        if prev_q is not None and q.dot(prev_q) < 0.0:
            q.negate()
        prev_q = q
        if mode == "QUATERNION":
            rots.append(tuple(q))
        elif mode == "AXIS_ANGLE":
            axis, angle = q.to_axis_angle()
            rots.append((angle, *axis))
        else:
            e = q.to_euler(mode, prev_e) if prev_e is not None else q.to_euler(mode)
            prev_e = e
            rots.append(tuple(e))
        locs.append(tuple(loc))
        scales.append(tuple(scale))
    path = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
    return {"location": np.array(locs), path: np.array(rots), "scale": np.array(scales)}


def _own_paths(arm) -> set[str]:
    """The data paths the armature's own animation keys: its action and its NLA strips."""
    ad = arm.animation_data
    if ad is None:
        return set()
    plays = [(ad.action, getattr(ad, "action_slot", None))]
    plays += [(s.action, getattr(s, "action_slot", None)) for t in ad.nla_tracks for s in t.strips]
    return {fc.data_path for act, slot in plays if act is not None for fc in rig.slot_fcurves(act, slot) or ()}


def bake(context, arm, start: int, end: int, report=None) -> int:
    """Key the joints the controls move on every frame from start to end, as they move them, in the character's own
    action, then remove the controls (remove()). The rotation is keyed on every joint; the location and scale where
    they leave rest, or where the joint has keys or a value of its own for them, which would show again without the
    controls. Keys of those joints in the range are replaced; others stay. Returns how many joints were
    keyed. report(done, total) is told the frames read."""
    scene = context.scene
    why = problem_bake(arm, scene, start, end)
    if why:
        raise Refused(why)
    pbs = followers(arm)
    frames = list(range(start, end + 1))
    rows = np.zeros((len(frames), len(pbs), 4, 4))
    frame, sub = scene.frame_current, scene.frame_subframe
    with rig.handlers_paused():
        try:
            for i, f in enumerate(frames):
                scene.frame_set(f)
                for k, pb in enumerate(pbs):
                    rows[i, k] = np.array(arm.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE",
                                                            to_space="LOCAL"))
                if report is not None:
                    report(i + 1, len(frames))
        finally:
            scene.frame_set(frame, subframe=sub)
    names = [pb.name for pb in pbs]
    remove(arm)
    small = SAME * _size(arm)
    own = _own_paths(arm)
    for k, name in enumerate(names):
        pb = arm.pose.bones[name]
        for path, values in _channels(pb, rows[:, k]).items():
            rest, near = {"location": (0.0, small), "scale": (1.0, SAME)}.get(path, (None, 0.0))
            if (rest is not None and np.abs(values - rest).max() <= near and pb.path_from_id(path) not in own
                    and np.abs(np.array(getattr(pb, path)) - rest).max() <= near):
                continue
            for f, v in zip(frames, values):
                setattr(pb, path, v.tolist())
                pb.keyframe_insert(path, frame=f, group=name)
    with rig.handlers_paused():
        scene.frame_set(frame, subframe=sub)
    return len(names)


# --------------------------------------------------------------------------- IK/FK switch


def is_ik(ctrl, limb: str) -> bool:
    return float(ctrl.get(C.switch_name(limb), 1.0)) >= 0.5


def switch(context, ctrl, limb: str) -> bool:
    """Switch a limb between IK and FK with the pose kept: the controls of the other mode are put where the limb is
    now, then the switch turns. Returns True when the limb is in IK now. With Auto Keying on, keys what it moved."""
    arm = ctrl[PROP_FOR]
    plan = plan_for(arm)
    snap = plan.snap[limb]
    pbs, bones = ctrl.pose.bones, ctrl.data.bones
    vl = context.view_layer
    vl.update()
    moved = []
    to_ik = not is_ik(ctrl, limb)
    if to_ik:
        target, result, fk_end = snap["target"]
        offset = bones[target].matrix_local.inverted() @ bones[result].matrix_local
        pbs[target].matrix = pbs[fk_end].matrix @ offset.inverted()
        pole, (a, b, c) = snap["pole"]
        point = C.pole_point(np.array(pbs[a].head), np.array(pbs[b].head), np.array(pbs[c].head),
                             np.array(pbs[pole].head - pbs[b].head), snap["distance"])
        m = pbs[pole].matrix.copy()
        m.translation = Vector(point.tolist())
        pbs[pole].matrix = m
        moved += [target, pole]
    else:
        for fk, source in snap["fk"]:
            pbs[fk].matrix = pbs[source].matrix.copy()
            vl.update()
            moved.append(fk)
    prop = C.switch_name(limb)
    ctrl[prop] = 1.0 if to_ik else 0.0
    if context.scene.tool_settings.use_keyframe_insert_auto:
        frame = context.scene.frame_current
        for name in moved:
            pb = pbs[name]
            rotation = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
                pb.rotation_mode, "rotation_euler")
            for path in ("location", rotation):
                pb.keyframe_insert(path, frame=frame, group=name)
        ctrl.keyframe_insert(f'["{prop}"]', frame=frame)
    ctrl.update_tag()
    vl.update()
    return to_ik


# --------------------------------------------------------------------------- operators


def _update(op, arm) -> None:
    try:
        rig.update_rig(arm, force=True)
    except rig.RigUpdateError as exc:
        op.report({"WARNING"}, f"The rig of {arm.name} then failed: {exc}")


class MFB_OT_body_controls_add(bpy.types.Operator):
    """Add IK feet and hands, FK arms and legs, and root, body, hips, chest, neck and head controls in an armature of
    their own: the body's joints follow them, and its skeleton and DNA stay as they are"""
    bl_idname = "mfb.body_controls_add"
    bl_label = "Add Animation Controls"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active object's character)")

    def execute(self, context):
        arm = character(context, self.armature)
        try:
            ctrl = add(context, arm)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Adding the controls failed, nothing changed: {exc}")
            return {"CANCELLED"}
        _update(self, arm)
        self.report({"INFO"}, f"Added {ctrl.name}: {len(followers(arm))} joints of {arm.name} follow it. Pose its "
                              f"controls in Pose Mode")
        return {"FINISHED"}


class MFB_OT_body_controls_switch(bpy.types.Operator):
    """Switch the limb between IK and FK; the controls of the other mode are put where the limb is, so the pose
    doesn't jump"""
    bl_idname = "mfb.body_controls_switch"
    bl_label = "Switch IK/FK"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active object's character)")
    limb: EnumProperty(items=[(k, v, "") for k, v in LIMB_LABELS.items()], name="Limb")

    def execute(self, context):
        arm = character(context, self.armature)
        ctrl = controls_of(arm)
        if ctrl is None:
            self.report({"ERROR"}, "Select a character with its Body Animation Controls")
            return {"CANCELLED"}
        if context.mode not in ("OBJECT", "POSE"):
            self.report({"ERROR"}, "Go back to Object Mode or Pose Mode first")
            return {"CANCELLED"}
        now = switch(context, ctrl, self.limb)
        _update(self, arm)
        self.report({"INFO"}, f"{LIMB_LABELS[self.limb]} of {arm.name}: {'IK' if now else 'FK'}")
        return {"FINISHED"}


class MFB_OT_body_controls_bake(bpy.types.Operator):
    """Key the body's joints on every frame of the scene's range as the controls move them, in the character's own
    action, then remove the controls. Keys of those joints in the range are replaced"""
    bl_idname = "mfb.body_controls_bake"
    bl_label = "Bake and Remove Controls"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active object's character)")
    frame_start: IntProperty(name="Start", default=-1, description="First frame; -1: the scene's")
    frame_end: IntProperty(name="End", default=-1, description="Last frame; -1: the scene's")

    def execute(self, context):
        arm = character(context, self.armature)
        scene = context.scene
        start = self.frame_start if self.frame_start >= 0 else scene.frame_start
        end = self.frame_end if self.frame_end >= 0 else scene.frame_end
        if context.mode not in ("OBJECT", "POSE"):
            self.report({"ERROR"}, "Go back to Object Mode or Pose Mode first")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, max(end - start + 1, 1))
        try:
            n = bake(context, arm, start, end, report=lambda done, total: wm.progress_update(done))
        except Refused as exc:
            self.report({"ERROR"}, f"Nothing baked: {exc}")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        _update(self, arm)
        self.report({"INFO"}, f"Keyed {n} joints of {arm.name} on frames {start}-{end} and removed its controls")
        return {"FINISHED"}


class MFB_OT_body_controls_remove(bpy.types.Operator):
    """Remove the controls without keys: the body's joints go back to their own keys and pose. What the controls
    were animated with goes with them (Bake and Remove Controls keeps it)"""
    bl_idname = "mfb.body_controls_remove"
    bl_label = "Remove Controls"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active object's character)")

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        arm = character(context, self.armature)
        if arm is None or not (followers(arm) or controls_of(arm)):
            self.report({"ERROR"}, "Select a character with its Body Animation Controls")
            return {"CANCELLED"}
        if context.mode not in ("OBJECT", "POSE"):
            self.report({"ERROR"}, "Go back to Object Mode or Pose Mode first")
            return {"CANCELLED"}
        n = remove(arm)
        _update(self, arm)
        self.report({"INFO"}, f"Removed the controls of {arm.name}: {n} joints follow their own keys again")
        return {"FINISHED"}


class MFB_OT_body_controls_pose(bpy.types.Operator):
    """Select the character's controls and switch to Pose Mode, to animate them"""
    bl_idname = "mfb.body_controls_pose"
    bl_label = "Pose Controls"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active object's character)")

    def execute(self, context):
        ctrl = controls_of(character(context, self.armature))
        if ctrl is None:
            self.report({"ERROR"}, "Select a character with its Body Animation Controls")
            return {"CANCELLED"}
        if not ctrl.visible_get(view_layer=context.view_layer):
            self.report({"ERROR"}, f"{ctrl.name} is hidden: show it (and its collection) in the Outliner first")
            return {"CANCELLED"}
        if context.object is not None and context.object.mode != "OBJECT":
            set_mode(context.object, "OBJECT")
        for obj in context.selected_objects:
            obj.select_set(False)
        ctrl.select_set(True)
        context.view_layer.objects.active = ctrl
        set_mode(ctrl, "POSE")
        return {"FINISHED"}


class MFB_PT_body_controls(bpy.types.Panel):
    bl_label = "Body Animation Controls"
    bl_idname = "MFB_PT_body_controls"
    bl_ui_units_x = 16          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        arm = character(context)
        if arm is None or not has_body(arm):
            layout.label(text="Select a character assembled with a body")
            return
        layout.label(text=arm.name, icon="OUTLINER_OB_ARMATURE")
        ctrl = controls_of(arm)
        if ctrl is None:
            if followers(arm):
                layout.label(text="Its joints follow another character's controls", icon="ERROR")
                layout.operator("mfb.body_controls_remove", icon="X")
                return
            layout.operator("mfb.body_controls_add", icon="CON_KINEMATIC")
            return
        layout.operator("mfb.body_controls_pose", icon="POSE_HLT")
        col = layout.column(align=True)
        for limb, label in LIMB_LABELS.items():
            row = col.row(align=True)
            row.prop(ctrl, f'["{C.switch_name(limb)}"]', text=f"{label} IK", slider=True)
            row.operator("mfb.body_controls_switch", text="To FK" if is_ik(ctrl, limb) else "To IK").limb = limb
        row = layout.row(align=True)
        row.label(text="Show:")
        for kind, label, _ in COLLECTIONS[:3]:
            coll = ctrl.data.collections.get(label)
            if coll is not None:
                row.prop(coll, "is_visible", text=label, toggle=True)
        layout.label(text="Body animation doesn't go to Unreal yet", icon="INFO")
        col = layout.column(align=True)
        col.operator("mfb.body_controls_bake", icon="KEYINGSET")
        col.operator("mfb.body_controls_remove", icon="X")


CLASSES = (MFB_OT_body_controls_add, MFB_OT_body_controls_switch, MFB_OT_body_controls_bake,
           MFB_OT_body_controls_remove, MFB_OT_body_controls_pose, MFB_PT_body_controls)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

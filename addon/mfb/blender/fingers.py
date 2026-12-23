"""Finger Controls: sliders on each hand that curl and spread the fingers (core.fingers says how far, and about which
axes).

Add Finger Controls puts the sliders on the hand bones (custom properties of hand_l and hand_r, keyable like any
property) and, on the finger joints (01, 02 and 03 of each finger), a Transformation constraint per turn, whose angle a
driver gives from the sliders. The drivers are simple expressions: Blender plays them with the add-on off and with
scripts not allowed. A turn comes after the joint's own rotation (its keys, a pose of the Hand Pose Library), so a pose
and the sliders add up. The body's RigLogic reads the joint with its turn (rig.joint_rotation): the hand's helper
joints follow the sliders.

Bake to Bones writes what the sliders give into the joints' own rotation, then removes the controls: keyed on every
frame of the scene's range when anything of the hands is animated (the sliders, the finger joints, NLA strips), else
set once, as a pose. Remove Finger Controls takes them off without baking: the fingers go back to their own rotation.
Each is one undo step.
"""
from __future__ import annotations

import time

import bpy
import numpy as np
from mathutils import Matrix

from ..core import fingers as F
from . import body_ui, keying, rig

PROP_FINGERS = "mfb_finger_controls"        # armature: the hands that have Finger Controls, "l", "r" or "lr"
KINDS = {"across": "Thumb Across", "spread": "Spread", "curl": "Curl"}
HAND_NAMES = {"l": "Left Hand", "r": "Right Hand"}
_ROTATIONS = ("rotation_quaternion", "rotation_euler", "rotation_axis_angle")


class Refused(Exception):
    """The operation can't run on this character; nothing was changed."""


def constraint_name(kind: str) -> str:
    return rig.TURN_PREFIX + KINDS[kind]


def sides(arm) -> str:
    """The hands of the armature that have Finger Controls: "", "l", "r" or "lr"."""
    if arm is None or arm.type != "ARMATURE":
        return ""
    return "".join(s for s in F.SIDES if s in str(arm.get(PROP_FINGERS, "")))


def rest(arm) -> dict:
    """Each bone's rest matrix in the armature's space: the joint frames core.fingers reads its axes from."""
    return {b.name: np.array(b.matrix_local) for b in arm.data.bones}


def slider_path(side: str, name: str) -> str:
    return f'pose.bones["{F.hand(side)}"]["{name}"]'


def _hands(which: str) -> str:
    return " and ".join(HAND_NAMES[s].lower() for s in which) if len(which) < 2 else "both hands"


def check(context, arm, changes: bool = True) -> None:
    """Raise Refused when Finger Controls can't be changed on this character now."""
    if arm is None:
        raise Refused("Pick a character assembled with a body")
    if arm.library is not None or arm.override_library is not None:
        raise Refused(f"{arm.name} is linked from another file: make it local first (Object > Library Override > "
                      f"Make, or Relations > Make Local)")
    if context.mode == "EDIT_ARMATURE":
        raise Refused("Go back to Object Mode or Pose Mode first")
    if changes and arm.get(rig.PROP_EDITING):
        raise Refused(f"Finish editing the pose of {arm.name} in the Pose Editor first")


# ------------------------------------------------------------------------------------------------ add


def add(arm) -> tuple[str, list[str]]:
    """Put Finger Controls on each hand of the armature that hasn't them: (the hands done, why others weren't). Raises
    Refused, changing nothing, when no hand can have them."""
    if rig.baked(arm):
        raise Refused(rig.baked_message(arm))
    have = sides(arm)
    todo = [s for s in F.SIDES if s not in have]
    if not todo:
        raise Refused(f"{arm.name} has Finger Controls on both hands already")
    bones = rest(arm)
    plans, skipped = {}, []
    for s in todo:
        try:
            plans[s] = F.plan(bones, s)
        except F.FingerError as exc:
            skipped.append(f"{HAND_NAMES[s]}: {exc}")
    if not plans:
        raise Refused(f"{arm.name} can't have Finger Controls: " + "; ".join(skipped))
    for s, turns in plans.items():
        _build(arm, s, turns)
    arm[PROP_FINGERS] = "".join(s for s in F.SIDES if s in have or s in plans)
    arm.update_tag()                            # the drivers read the sliders at the next evaluation
    return "".join(plans), skipped


def _build(arm, side: str, turns) -> None:
    pbs = arm.pose.bones
    hand = pbs[F.hand(side)]
    for sl in F.sliders():
        if not isinstance(hand.get(sl.name), float):
            hand[sl.name] = 0.0
        hand.id_properties_ui(sl.name).update(min=sl.low, max=sl.high, soft_min=sl.low, soft_max=sl.high,
                                              default=0.0, description=sl.description)
    for t in turns:
        pb = pbs[t.joint]
        name = constraint_name(t.kind)
        old = pb.constraints.get(name)
        if old is not None:                     # left by an earlier version, or copied with the bone
            _drop(arm, pb, old)
        con = pb.constraints.new("TRANSFORM")
        con.name = name
        con.target = arm
        con.subtarget = pb.parent.name if pb.parent is not None else ""     # unused: its range is nothing (below)
        con.map_to = "ROTATION"
        con.mix_mode_rot = "AFTER"              # after the joint's own rotation: a pose and the sliders add up
        con.owner_space = con.target_space = "LOCAL"
        con.to_euler_order = "XYZ"
        con.show_expanded = False
        # every "from" range is 0 to 0: the constraint gives its "to" minimum, whatever the target does
        drv = con.driver_add(f"to_min_{'xyz'[t.axis]}_rot").driver
        drv.type = "SCRIPTED"
        for slider, share in t.inputs:
            if share:
                var = drv.variables.new()
                var.name = slider
                var.type = "SINGLE_PROP"
                var.targets[0].id = arm
                var.targets[0].data_path = f'pose.bones["{hand.name}"]["{slider}"]'
        drv.expression = F.expression(t)


# ------------------------------------------------------------------------------------------------ remove


def _drop(arm, pb, con) -> None:
    """Remove a constraint and the drivers of its properties."""
    ad = arm.animation_data
    if ad is not None:
        start = f'pose.bones["{pb.name}"].constraints["{con.name}"].'
        for fc in [fc for fc in ad.drivers if fc.data_path.startswith(start)]:
            ad.drivers.remove(fc)
    pb.constraints.remove(con)


def remove(arm, which: str | None = None) -> int:
    """Take Finger Controls off the hands `which` (all by default): the constraints and their drivers, the sliders and
    their keys in the armature's own action. Gives how many keyed sliders lost their keys."""
    which = sides(arm) if which is None else which
    pbs = arm.pose.bones
    for s in which:
        for f in F.FINGERS:
            for name in F.segments(f, s):
                pb = pbs.get(name)
                for con in [c for c in pb.constraints if c.type == "TRANSFORM"
                            and c.name.startswith(rig.TURN_PREFIX)] if pb is not None else ():
                    _drop(arm, pb, con)
    paths = {slider_path(s, n) for s in which for n in F.SLIDER_NAMES}
    ad, keyed = arm.animation_data, 0
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    if fcurves is not None and not keying.action_problem(arm, strips=False):    # one that others play keeps its keys
        for fc in [fc for fc in fcurves if fc.data_path in paths]:
            fcurves.remove(fc)
            keyed += 1
    for s in which:
        hand = pbs.get(F.hand(s))
        for n in F.SLIDER_NAMES:
            if hand is not None and n in hand:
                del hand[n]
    left = "".join(s for s in sides(arm) if s not in which)
    if left:
        arm[PROP_FINGERS] = left
    elif PROP_FINGERS in arm:
        del arm[PROP_FINGERS]
    arm.update_tag()
    return keyed


# ------------------------------------------------------------------------------------------------ bake


def values(arm, side: str) -> dict:
    """The sliders of a hand, now."""
    hand = arm.pose.bones.get(F.hand(side))
    return {n: float(hand.get(n, 0.0)) if hand is not None else 0.0 for n in F.SLIDER_NAMES}


def animated(arm, which: str) -> bool:
    """Whether anything that moves the controlled fingers is animated: a slider or a finger joint's rotation keyed in
    the armature's own action, or any NLA strip of the armature."""
    ad = arm.animation_data
    if ad is None:
        return False
    if any(len(t.strips) for t in ad.nla_tracks):
        return True
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None))
    if fcurves is None:
        return False
    paths = {slider_path(s, n) for s in which for n in F.SLIDER_NAMES}
    paths |= {f'pose.bones["{j}"].{p}' for s in which for f in F.FINGERS for j in F.segments(f, s) for p in _ROTATIONS}
    return any(fc.data_path in paths for fc in fcurves)


def _set_rotation(pb, q, before) -> None:
    """Give a pose bone a rotation (a Quaternion) in its own rotation mode, the nearest to `before` (the one it gave
    the frame before, or None)."""
    mode = pb.rotation_mode
    if mode == "QUATERNION":
        if before is not None and q.dot(before) < 0:
            q = -q
        pb.rotation_quaternion = q
    elif mode == "AXIS_ANGLE":
        axis, a = q.to_axis_angle()
        pb.rotation_axis_angle = (a, *axis)
    else:
        pb.rotation_euler = q.to_euler(mode, pb.rotation_euler)


def _rotation_path(pb) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(pb.rotation_mode,
                                                                                          "rotation_euler")


def bake(context, arm) -> tuple[int, int]:
    """Write what the sliders give into the finger joints' own rotation, then remove the controls (bake: the module
    says how): (frames keyed, 0 when set once as a pose; joints)."""
    which = sides(arm)
    bones = rest(arm)
    plans = {s: F.by_joint(F.plan(bones, s)) for s in which}
    pbs = arm.pose.bones
    joints = [(pbs[j], s, turns) for s in which for j, turns in plans[s].items()]
    scene = context.scene
    keyed = animated(arm, which)
    why = keying.action_problem(arm) if keyed else ""
    if why:
        raise Refused(why)
    now = scene.frame_current
    frames = list(range(scene.frame_start, scene.frame_end + 1)) if keyed else [now]
    out = {pb.name: [] for pb, _, _ in joints}
    wm = context.window_manager
    wm.progress_begin(0, len(frames))
    try:
        with rig.handlers_paused():         # the rigs don't run on each frame read: the bake reads the sliders
            for i, frame in enumerate(frames):
                if keyed:
                    scene.frame_set(frame)
                now_values = {s: values(arm, s) for s in which}
                for pb, s, turns in joints:
                    base = np.array(pb.matrix_basis.to_quaternion().to_matrix())
                    out[pb.name].append(Matrix(F.turned(base, turns, now_values[s]).tolist()).to_quaternion())
                wm.progress_update(i)
            remove(arm, which)
            for pb, _, _ in joints:
                before = None
                for frame, q in zip(frames, out[pb.name]):
                    _set_rotation(pb, q, before)
                    before = pb.rotation_quaternion.copy() if pb.rotation_mode == "QUATERNION" else q
                    if keyed:
                        pb.keyframe_insert(_rotation_path(pb), frame=frame, group=pb.name)
            if keyed:
                scene.frame_set(now)
    finally:
        wm.progress_end()
    return (len(frames) if keyed else 0), len(joints)


def key_sliders(arm, frame: int) -> int:
    """Key every slider of the controlled hands at a frame: how many."""
    count = 0
    for s in sides(arm):
        hand = arm.pose.bones[F.hand(s)]
        for n in F.SLIDER_NAMES:
            if n in hand:
                hand.keyframe_insert(f'["{n}"]', frame=frame, group=hand.name)
                count += 1
    return count


def _run_rig(arm) -> None:
    """Let the body rig catch up with the fingers now (its helper joints), without stopping on a rig that fails."""
    try:
        rig.update_rig(arm, force=True)
    except rig.RigUpdateError as exc:
        print(f"[mfb] Finger Controls: {exc}")


# ------------------------------------------------------------------------------------------------ operators


class MFB_OT_fingers_add(bpy.types.Operator):
    """Put Curl and Spread sliders for each finger, and Fist, Spread All and Thumb Across for each hand, on the
    character's hands. They are custom properties of hand_l and hand_r, keyable like any property"""
    bl_idname = "mfb.fingers_add"
    bl_label = "Add Finger Controls"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = body_ui.body_rig(context)
        return arm is not None and len(sides(arm)) < len(F.SIDES)

    def execute(self, context):
        arm = body_ui.body_rig(context)
        try:
            check(context, arm)
            done, skipped = add(arm)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _run_rig(arm)
        self.report({"INFO"}, f"Finger Controls on {arm.name}: {_hands(done)}. The sliders are in the Body Shape "
                              f"panel and on the hand bones (Bone > Custom Properties)")
        for text in skipped:
            self.report({"WARNING"}, f"No Finger Controls on the {text}")
        return {"FINISHED"}


class MFB_OT_fingers_key(bpy.types.Operator):
    """Key every finger slider of the character at the current frame"""
    bl_idname = "mfb.fingers_key"
    bl_label = "Key Sliders"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(sides(body_ui.body_rig(context)))

    def execute(self, context):
        arm = body_ui.body_rig(context)
        try:
            check(context, arm, changes=False)
            why = keying.action_problem(arm, strips=False)
            if why:
                raise Refused(why)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        n = key_sliders(arm, context.scene.frame_current)
        self.report({"INFO"}, f"Keyed {n} finger sliders of {arm.name} at frame {context.scene.frame_current}")
        return {"FINISHED"}


class MFB_OT_fingers_bake(bpy.types.Operator):
    """Turn what the finger sliders give into rotations of the finger joints themselves, keyed on every frame of the
    scene's range when the sliders or the fingers are animated, then remove the sliders. Do this before exporting the
    animation: other applications don't run the sliders"""
    bl_idname = "mfb.fingers_bake"
    bl_label = "Bake to Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(sides(body_ui.body_rig(context)))

    def execute(self, context):
        arm = body_ui.body_rig(context)
        try:
            check(context, arm)
            started = time.monotonic()
            frames, joints = bake(context, arm)
        except (Refused, F.FingerError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _run_rig(arm)
        if frames:
            self.report({"INFO"}, f"Baked the finger sliders of {arm.name} into {joints} joints, keyed on {frames} "
                                  f"frames ({time.monotonic() - started:.1f} s), and removed the sliders")
        else:
            self.report({"INFO"}, f"Nothing of the hands is animated: the pose the sliders gave is now {joints} joints' "
                                  f"own rotation (not keyed), and the sliders are removed")
        return {"FINISHED"}


class MFB_OT_fingers_remove(bpy.types.Operator):
    """Remove the finger sliders without baking them: the fingers go back to their own rotation (their keys, a pose)"""
    bl_idname = "mfb.fingers_remove"
    bl_label = "Remove Finger Controls"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(sides(body_ui.body_rig(context)))

    def execute(self, context):
        arm = body_ui.body_rig(context)
        try:
            check(context, arm, changes=False)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        keyed = remove(arm)
        _run_rig(arm)
        self.report({"INFO"}, f"Removed the Finger Controls of {arm.name}"
                              + (f", and the keys of {keyed} sliders" if keyed else ""))
        return {"FINISHED"}


class MFB_PT_fingers(bpy.types.Panel):
    bl_label = "Finger Controls"
    bl_idname = "MFB_PT_fingers"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        arm = body_ui.body_rig(context)
        if arm is None:
            layout.label(text="Pick a character assembled with a body")
            return
        which = sides(arm)
        if len(which) < len(F.SIDES):
            layout.operator("mfb.fingers_add", icon="HAND")
        if not which:
            layout.label(text="Sliders that curl and spread the fingers")
            return
        pbs = arm.pose.bones
        by_name = {sl.name: sl for sl in F.sliders()}
        for s in which:
            hand = pbs.get(F.hand(s))
            if hand is None:
                continue
            box = layout.box()
            box.label(text=HAND_NAMES[s], icon="HAND")
            col = box.column(align=True)
            for n in ("fist", "spread_all", "thumb_across"):
                if n in hand:
                    col.prop(hand, f'["{n}"]', text=by_name[n].label, slider=True)
            grid = box.grid_flow(row_major=True, columns=3, even_columns=False, align=True)
            for f in F.FINGERS:
                grid.label(text=f.title())
                for kind in ("curl", "spread"):
                    n = f"{kind}_{f}"
                    if n in hand:
                        grid.prop(hand, f'["{n}"]', text=kind.title(), slider=True)
                    else:
                        grid.label(text="")
        layout.operator("mfb.fingers_key", icon="KEY_HLT")
        row = layout.row(align=True)
        row.operator("mfb.fingers_bake", icon="ACTION")
        row.operator("mfb.fingers_remove", icon="X", text="Remove")


CLASSES = (MFB_OT_fingers_add, MFB_OT_fingers_key, MFB_OT_fingers_bake, MFB_OT_fingers_remove, MFB_PT_fingers)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

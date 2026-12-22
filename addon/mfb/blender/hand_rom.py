"""Hand Range of Motion (Body Shape > Hand Range of Motion): an animation that bends every finger and the wrist, to
check a hand edit, a glove or a ring in many poses.

core.hand_rom gives the poses: the angles of the body DNA's own hand correctives, so each one is reached exactly,
then the spread, the fist, the thumb across the palm and the wrist to each side, from the hand's rest frames. They
are keyed one after another on a new action, each pose going from the rest to the pose and back over Frames per Pose.
The character's own action is set aside for it, kept, and comes back with Remove, which deletes the action and puts
the hand joints' rotations and the scene's end frame back as they were.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Quaternion

from ..core import hand_rom as H
from . import body_ui, keying, rig

PROP = keying.PROP_ROM           # armature: {"action", "previous", "slot", "frame_end", "bones", "start", "end"}
GROUP = "Hand ROM"              # the F-curve group of every key
HANDS = {"BOTH": ("l", "r"), "LEFT": ("l",), "RIGHT": ("r",)}
HAND_WORDS = {"BOTH": "both hands", "LEFT": "the left hand", "RIGHT": "the right hand"}


class _Refused(Exception):
    """The animation can't be made or removed now; nothing was changed."""


class MFB_HandRomState(bpy.types.PropertyGroup):
    hand: EnumProperty(name="Hand", default="BOTH",
                       items=(("BOTH", "Both", "Pose both hands at the same time"),
                              ("LEFT", "Left", "Pose the character's left hand only"),
                              ("RIGHT", "Right", "Pose the character's right hand only")))
    step: IntProperty(name="Frames per Pose", default=20, min=4, max=240,
                      description="How long each pose takes: from the rest to the pose, then back")
    fingers: BoolProperty(name="Finger Curl and Push", default=True,
                          description="Each finger curls, then bends back, by the angles of the body's own "
                                      "corrective poses, so every finger corrective is reached")
    spread: BoolProperty(name="Spread", default=True, description="The fingers spread apart, the thumb out")
    fist: BoolProperty(name="Fist", default=True, description="Every finger curled, the thumb over them")
    thumb: BoolProperty(name="Thumb Across", default=True,
                        description="The thumb across the palm, toward the little finger's knuckle")
    wrist: BoolProperty(name="Wrist", default=True,
                        description="The wrist down and up, by the angles of the body's own corrective poses, then "
                                    "toward the thumb and toward the little finger")
    status: StringProperty()


def _st(context) -> MFB_HandRomState:
    return context.scene.mfb_hand_rom


def _sections(st) -> list[str]:
    on = {"FINGERS": st.fingers, "SPREAD": st.spread, "FIST": st.fist, "THUMB": st.thumb, "WRIST": st.wrist}
    return [s for s in H.SECTIONS if on[s]]


def made(arm) -> bool:
    """Whether the character has a hand range of motion to remove."""
    return arm is not None and bool(arm.get(PROP))


def rest_frames(arm) -> dict:
    """{joint: 4x4 rest matrix in the armature's space} of the bones named like hand joints."""
    out = {}
    for b in arm.data.bones:
        if H.parse_joint(b.name) is not None:
            out[b.name] = np.array(b.matrix_local, np.float64)
    return out


def _check(context, arm) -> None:
    """Raise _Refused when the character's hands can't be keyed now."""
    if arm.library is not None:
        raise _Refused(f"{arm.name} is linked from another file: make it local or an override first")
    if rig.baked(arm):
        raise _Refused(rig.baked_message(arm))
    if arm.get(rig.PROP_EDITING) == "body":
        raise _Refused(f"Finish editing the pose of {arm.name} in the Pose Editor first")
    if context.mode not in ("OBJECT", "POSE"):
        raise _Refused("Go back to Object Mode or Pose Mode first")
    ad = arm.animation_data
    if ad is not None and ad.use_tweak_mode:
        raise _Refused(f"{arm.name} is in NLA tweak mode: leave it (Tab in the NLA editor), then try again")


# ------------------------------------------------------------------------------------------------ rotations


def _path(pb) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(pb.rotation_mode,
                                                                                          "rotation_euler")


def _get(pb) -> list[float]:
    return list(getattr(pb, _path(pb)))


def _set(pb, q) -> str:
    """Give the pose bone the rotation q (w, x, y, z) in its own rotation mode; returns the property it went to."""
    rot = Quaternion([float(v) for v in q])
    path = _path(pb)
    if path == "rotation_quaternion":
        pb.rotation_quaternion = rot
    elif path == "rotation_axis_angle":
        axis, angle = rot.to_axis_angle()
        pb.rotation_axis_angle = (angle, *axis)
    else:
        pb.rotation_euler = rot.to_euler(pb.rotation_mode)
    return path


# ------------------------------------------------------------------------------------------------ make and remove


def _slot_id(ad) -> str:
    slot = getattr(ad, "action_slot", None)
    return getattr(slot, "identifier", "") if slot is not None else ""


def _restore_action(ad, previous, slot_id: str) -> None:
    ad.action = previous
    if previous is not None and slot_id and hasattr(previous, "slots"):
        slot = previous.slots.get(slot_id)
        if slot is not None and getattr(ad, "action_slot", None) != slot:
            ad.action_slot = slot


def make(context, arm, hand: str, step: int, sections) -> dict:
    """Key the hand range of motion on a new action of the armature. Returns what was done: {"poses", "start",
    "end", "action", "reaches", "unreached"}. Raises _Refused (nothing changed) when it can't."""
    _check(context, arm)
    sides = HANDS[hand]
    if not sections:
        raise _Refused("Turn on at least one of Finger Curl and Push, Spread, Fist, Thumb Across and Wrist")
    rt = rig.runtime(arm, "body")
    cors = H.correctives(rt.dna)
    try:
        poses = H.plan(cors, rest_frames(arm), sides, sections)
    except H.HandRomError as exc:
        raise _Refused(str(exc)) from None
    joints = H.joints(poses)
    missing = [j for j in joints if arm.pose.bones.get(j) is None]
    why = keying.controls_problem(arm, joints)
    if why:
        raise _Refused(f"{why}, or turn Wrist off")
    if not poses or missing:
        raise _Refused(f"{arm.name} has no bone {missing[0]}" if missing else "Nothing to key for these options")

    scene = context.scene
    record = arm.get(PROP)
    ad = arm.animation_data or arm.animation_data_create()
    if record:                                  # made before: replace its action, keep what it set aside
        old = record.get("action")
        if old is not None and ad.action == old:
            previous, slot_id = record.get("previous"), record.get("slot", "")
        else:
            previous, slot_id = ad.action, _slot_id(ad)
        bones = {k: list(v) for k, v in record.get("bones", {}).items()}
        frame_end = int(record.get("frame_end", scene.frame_end))
        if old is not None:
            if ad.action == old:
                ad.action = None
            bpy.data.actions.remove(old)
    else:
        previous, slot_id, bones, frame_end = ad.action, _slot_id(ad), {}, scene.frame_end
    for j in joints:                            # their rotations before the first make, to give back
        bones.setdefault(j, _get(arm.pose.bones[j]))

    action = bpy.data.actions.new(f"{arm.name} Hand ROM")
    ad.action = action
    start = scene.frame_start
    times = H.timing(len(poses), start, step)
    pbs = arm.pose.bones
    try:
        for j in joints:
            pbs[j].keyframe_insert(_set(pbs[j], H.IDENTITY), frame=start, group=GROUP)
        for pose, (before, peak, after) in zip(poses, times):
            for j, q in pose.rotations.items():
                for frame, value in ((before, H.IDENTITY), (peak, q), (after, H.IDENTITY)):
                    pbs[j].keyframe_insert(_set(pbs[j], value), frame=frame, group=GROUP)
    except Exception:
        _restore_action(ad, previous, slot_id)  # give back what plays and the bones; undo has the rest
        bpy.data.actions.remove(action)
        for name, values in bones.items():
            setattr(pbs[name], _path(pbs[name]), values)
        if record:
            del arm[PROP]
        raise
    end = times[-1][2]
    entry = {"action": action, "slot": slot_id, "bones": bones, "frame_end": frame_end, "start": start, "end": end}
    if previous is not None:
        entry["previous"] = previous            # an ID property holds it: it isn't lost while it plays nowhere
    arm[PROP] = entry
    scene.frame_end = end
    scene.frame_set(start)
    reaches = sorted({r for p in poses for r in p.reaches})
    return {"poses": poses, "start": start, "end": end, "action": action, "reaches": reaches,
            "unreached": H.unreached(cors, poses, sides) if "FINGERS" in sections and "WRIST" in sections else []}


def remove(context, arm) -> str:
    """Delete the hand range of motion's action and give back what it set aside. Returns what plays now."""
    record = arm.get(PROP)
    if not record:
        raise _Refused(f"{arm.name} has no hand range of motion to remove")
    if arm.library is not None:
        raise _Refused(f"{arm.name} is linked from another file: make it local or an override first")
    ad = arm.animation_data
    if ad is not None and ad.use_tweak_mode:
        raise _Refused(f"{arm.name} is in NLA tweak mode: leave it (Tab in the NLA editor), then try again")
    action, previous = record.get("action"), record.get("previous")
    if ad is not None and action is not None and ad.action == action:
        _restore_action(ad, previous, record.get("slot", ""))
    if action is not None:
        bpy.data.actions.remove(action)
    for name, values in record.get("bones", {}).items():
        pb = arm.pose.bones.get(name)
        if pb is not None and len(values) == len(_get(pb)):
            setattr(pb, _path(pb), [float(v) for v in values])
    scene = context.scene
    if scene.frame_end == record.get("end"):    # one the user changed since stays
        scene.frame_end = max(int(record.get("frame_end", scene.frame_end)), scene.frame_start)
    del arm[PROP]
    scene.frame_set(scene.frame_current)
    now = arm.animation_data.action if arm.animation_data is not None else None
    return now.name if now is not None else ""


class MFB_OT_hand_rom(bpy.types.Operator):
    """Key an animation that bends every finger and the wrist, on a new action: each finger's curl and push by the
    body's corrective angles, the spread, a fist, the thumb across the palm and the wrist up, down and to the sides"""
    bl_idname = "mfb.hand_rom"
    bl_label = "Hand Range of Motion"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None

    def execute(self, context):
        st, arm = _st(context), body_ui.body_rig(context)
        try:
            done = make(context, arm, st.hand, st.step, _sections(st))
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        n, hand = len(done["poses"]), HAND_WORDS[st.hand]
        st.status = (f"Keyed {n} pose{'s' * (n != 1)} of {hand} on frames {done['start']}-{done['end']}, reaching "
                     f"{len(done['reaches'])} hand correctives")
        self.report({"INFO"}, f"{st.status}, in the action {done['action'].name}. Play it, or run the Penetration "
                              f"Report over these frames; Remove gives back {arm.name}'s own animation")
        if done["unreached"]:
            self.report({"WARNING"}, f"No pose reaches {len(done['unreached'])} hand correctives, such as "
                                     f"{done['unreached'][0]}")
        if not arm.get(rig.PROP_BODY_RIG):
            self.report({"WARNING"}, f"The body rig of {arm.name} is off: the hands move, but their corrective "
                                     f"shapes and joints don't show")
        return {"FINISHED"}


class MFB_OT_hand_rom_remove(bpy.types.Operator):
    """Delete the hand range of motion's action, and give back the character's own action, the hand joints'
    rotations and the scene's end frame"""
    bl_idname = "mfb.hand_rom_remove"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return made(body_ui.body_rig(context))

    def execute(self, context):
        st, arm = _st(context), body_ui.body_rig(context)
        try:
            now = remove(context, arm)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.status = (f"Removed the hand range of motion: {arm.name} plays {now} again" if now else
                     "Removed the hand range of motion")
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_PT_hand_rom(bpy.types.Panel):
    bl_label = "Hand Range of Motion"
    bl_idname = "MFB_PT_hand_rom"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None

    def draw(self, context):
        st, arm = _st(context), body_ui.body_rig(context)
        layout = self.layout
        layout.row().prop(st, "hand", expand=True)
        layout.prop(st, "step")
        col = layout.column(heading="Include", align=True)
        for name in ("fingers", "spread", "fist", "thumb", "wrist"):
            col.prop(st, name)
        row = layout.row(align=True)
        row.operator("mfb.hand_rom", text="Make Animation" if not made(arm) else "Make Again", icon="VIEW_PAN")
        row.operator("mfb.hand_rom_remove", icon="X")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_HandRomState, MFB_OT_hand_rom, MFB_OT_hand_rom_remove, MFB_PT_hand_rom)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hand_rom = PointerProperty(type=MFB_HandRomState)


def unregister():
    del bpy.types.Scene.mfb_hand_rom
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

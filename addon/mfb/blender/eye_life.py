"""Blink and Eye Life: natural blinks and small eye movements over a frame range, on a track of their own.

core/eye_life.py works out the blinks and eye jumps from a seed. Here they are keyed on three properties of the face
rig's armature (rig.LIFE_PROPS: blink, look left, look up), in an action of their own played by the NLA track
"MFB Blink and Eye Life" on the armature. The rig puts them on top of whatever drives the face (rig._life_gui,
rig._life_raw): the face board's blink and eye knobs, the eye aim, or in Raw Attributes mode the raw blink, widen and
look controls. So the user's own keys stay as they are, whatever action they are in (an NLA track plays under the
armature's own action, but that never keys these properties), and the track mutes or goes in one click. What the face
does reaches Unreal with the rest: Export to Unreal's face curves are read from the rig on each frame.

Keys of the layer inside the frame range are replaced; those outside it stay, so ranges can be added one by one. The
animation's own blinks (the blink knobs, or the raw eyeBlink attributes, in the action of the board or armature) are
kept clear. Optionally a blink comes with each fast head turn, read from the neck and head bones' keys.
"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Euler, Quaternion

from ..core import eye_life as EL
from . import bake, faceboard, rig
from .build import FOLLOW

TRACK = rig.LIFE_TRACK
PROP_LIFE = "mfb_life"              # action: the armature whose Blink and Eye Life it holds (an ID pointer)
CHANNELS = dict(zip(("blink", "look_x", "look_y"), rig.LIFE_PROPS))
DESCRIPTIONS = {
    "blink": "Blink and Eye Life: how far the eyes blink on top of the animation (0 open as animated, 1 shut)",
    "look_x": "Blink and Eye Life: degrees the eyes turn to the character's left on top of the animation",
    "look_y": "Blink and Eye Life: degrees the eyes turn up on top of the animation",
}
HEAD_BONES = ("neck_01", "neck_02", "head")
EYES = (("NONE", "None", "No eye movement: blinks only"),
        ("SUBTLE", "Subtle", "Small jumps every second or so, as a calm face makes"),
        ("LIVELY", "Lively", "Bigger, more frequent jumps, as a face looking around makes"))


# --------------------------------------------------------------------------- the layer


def layer(arm):
    """(track, strip, action) of the armature's Blink and Eye Life, or None."""
    ad = arm.animation_data
    track = ad.nla_tracks.get(TRACK) if ad is not None else None
    if track is None:
        return None
    strip = next((st for st in track.strips if st.action is not None), None)
    return track, strip, strip.action if strip is not None else None


def problem(arm, start: int, end: int) -> str:
    """Why Blink and Eye Life can't go on this armature over frames start-end, or ""."""
    if arm is None or arm.type != "ARMATURE" or not arm.get(rig.PROP_RIG):
        return "Choose a character's rig: none is named, active or alone in the scene"
    if not arm.get("mfb_head_dna"):
        return f"{arm.name} has no face rig: use the head rig's row in the Face Rig panel"
    if rig.baked(arm):
        return rig.baked_message(arm)
    if arm.library is not None or arm.override_library is not None:
        return f"{arm.name} comes from a linked file: keys can't go on it here"
    if end - start < 4:
        return f"The frame range {start}-{end} is too short: give it at least 5 frames"
    ad = arm.animation_data
    if ad is not None:
        if ad.use_tweak_mode:
            return f"{arm.name} is in NLA tweak mode: leave it (Tab in the NLA editor), then try again"
        if not ad.use_nla:
            return (f"{arm.name} has its NLA turned off, so the Blink and Eye Life track wouldn't play: turn it on "
                    f"in the NLA editor, then try again")
        solo = [t.name for t in ad.nla_tracks if t.is_solo and t.name != TRACK]
        if solo:
            return f"{arm.name} plays only its soloed NLA track {solo[0]}: un-solo it, then try again"
    lay = layer(arm)
    if lay is not None and lay[2] is not None and lay[2].library is not None:
        return f"{arm.name}'s Blink and Eye Life plays an action from a linked file: Remove it first"
    return ""


def _props(arm) -> None:
    """The properties the layer animates, at 0 where they're missing, with their tooltips."""
    for kind, prop in CHANNELS.items():
        if prop not in arm:
            arm[prop] = 0.0
            arm.id_properties_ui(prop).update(description=DESCRIPTIONS[kind])


def _action(arm, lay):
    """The layer's action, made if there is none and copied if it isn't this armature's alone (a copy of the
    character plays the original's), and its slot (None before Blender 4.4)."""
    act = lay[2] if lay is not None else None
    if act is not None and (act.get(PROP_LIFE) != arm or act.users > 1):
        act = act.copy()
    if act is None:
        act = bpy.data.actions.new(f"MFB_life_{arm.name}")
    act[PROP_LIFE] = arm
    if not hasattr(act, "slots"):
        return act, None
    slot = act.slots[0] if len(act.slots) else act.slots.new(id_type="OBJECT", name=arm.name)
    return act, slot


def _fcurves(act, slot):
    if slot is None:
        return act.fcurves
    lay = act.layers[0] if len(act.layers) else act.layers.new("Life")
    strip = lay.strips[0] if len(lay.strips) else lay.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True).fcurves


def _key(fcurves, path: str, keys, start: int, end: int, interpolation: str) -> None:
    """The channel's keys within start-end replaced with `keys`; those outside stay."""
    fc = fcurves.find(path, index=0) or bake._new_fcurve(fcurves, path, 0, "Blink and Eye Life")
    pts = fc.keyframe_points
    for i in range(len(pts) - 1, -1, -1):
        if start - 0.5 <= pts[i].co[0] <= end + 0.5:
            pts.remove(pts[i], fast=True)
    for frame, value in keys:
        kp = pts.insert(frame, value, options={"FAST"})
        kp.interpolation = interpolation
        kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
    fc.update()


def write(arm, life: EL.Life, start: int, end: int) -> None:
    """Key the layer's channels over start-end and play its action from the track, over all of its keys."""
    _props(arm)
    lay = layer(arm)
    act, slot = _action(arm, lay)
    fcurves = _fcurves(act, slot)
    for kind, prop in CHANNELS.items():
        _key(fcurves, f'["{prop}"]', life.keys[kind], start, end, "BEZIER" if kind == "blink" else "LINEAR")
    frames = [kp.co[0] for fc in fcurves for kp in fc.keyframe_points]
    act.use_frame_range = True
    act.frame_start, act.frame_end = min(frames), max(max(frames), min(frames) + 1)
    ad = arm.animation_data or arm.animation_data_create()
    track = lay[0] if lay is not None else None
    if track is None:
        track = ad.nla_tracks.new()
        track.name = TRACK
    old = lay[2] if lay is not None else None
    for st in list(track.strips):
        track.strips.remove(st)
    if old is not None and old != act and old.users == 0 and old.get(PROP_LIFE) == arm:
        bpy.data.actions.remove(old)
    strip = track.strips.new(TRACK, int(act.frame_start), act)
    if slot is not None and getattr(strip, "action_slot", slot) != slot:
        strip.action_slot = slot
    strip.blend_type = "REPLACE"
    strip.extrapolation = "HOLD"            # every channel is 0 at the ends: 0 outside the keys


def remove(arm) -> bool:
    """Remove the armature's Blink and Eye Life: its track, its action (when nothing else plays it) and the
    properties it animated. False when it had none."""
    lay = layer(arm)
    had = lay is not None or any(p in arm for p in rig.LIFE_PROPS)
    if lay is not None:
        track, _, act = lay
        arm.animation_data.nla_tracks.remove(track)
        if act is not None and act.users == 0 and act.get(PROP_LIFE) == arm:
            bpy.data.actions.remove(act)
    for p in rig.LIFE_PROPS:
        if p in arm:
            del arm[p]
    return had


# --------------------------------------------------------------------------- what the animation already does


def _own_fcurve(idb, path: str, index: int = 0):
    ad = idb.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    fc = fcurves.find(path, index=index) if fcurves is not None else None
    return fc if fc is not None and not fc.mute else None


def own_blinks(arm, start: int, end: int) -> list[float]:
    """The animation's own blink on each frame (0 open, 1 shut; the more shut eye), from the keys of the blink knobs
    (Face Board mode) or of the raw eyeBlink attributes (Raw Attributes mode) in the board's or armature's action. A
    channel without keys counts at its value now."""
    n = end - start + 1
    out = [0.0] * n
    sources = []
    if arm.get(rig.PROP_DRIVE, "BOARD") == "RAW":
        root = arm.pose.bones.get(rig.FACE_ROOT)
        if root is not None:
            for attr in ("eyeBlinkL", "eyeBlinkR"):
                path = f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]'
                sources.append((_own_fcurve(arm, path), float(root.get(attr, 0.0)), 1.0))
    else:
        board = bpy.data.objects.get(arm.get(rig.PROP_BOARD_NAME, ""))
        if board is not None and faceboard.PROP_GUI_MAP in board:
            rt = rig.runtime(arm, "head")
            flat = list(board[faceboard.PROP_GUI_MAP])
            units = faceboard._units(board, len(flat) // 2)
            now = faceboard.read_gui(board)
            for i in rt.blink_gui:
                if i < 0 or flat[2 * i] < 0:
                    continue
                path = board.pose.bones[flat[2 * i]].path_from_id("location")
                sources.append((_own_fcurve(board, path, flat[2 * i + 1]), float(now[i]), 1.0 / float(units[i])))
    for fc, value, scale in sources:
        for k in range(n):
            v = fc.evaluate(start + k) * scale if fc is not None else value
            out[k] = max(out[k], v)
    return out


def _head_owner(arm, pb):
    """The armature and pose bone whose keys turn this bone: on a split skeleton, the body's it follows."""
    con = next((c for c in pb.constraints if c.name.startswith(FOLLOW) and c.type == "COPY_TRANSFORMS"
                and c.target is not None and c.target.type == "ARMATURE"), None)
    if con is not None:
        other = con.target.pose.bones.get(con.subtarget or pb.name)
        if other is not None:
            return con.target, other
    return arm, pb


def head_speeds(arm, start: int, end: int, fps: float) -> list[float]:
    """How fast the head turns on the neck (degrees per second) from each frame to the next, from the rotation keys
    of neck_01, neck_02 and head in their armature's action: the sum of each bone's turn."""
    n = end - start + 1
    speeds = [0.0] * n
    for name in HEAD_BONES:
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        owner, pb = _head_owner(arm, pb)
        mode = pb.rotation_mode
        prop = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
        base = pb.path_from_id(prop)
        now = list(getattr(pb, prop))
        curves = [_own_fcurve(owner, base, i) for i in range(len(now))]
        if not any(curves):
            continue
        quats = []
        for k in range(n):
            v = [fc.evaluate(start + k) if fc is not None else now[i] for i, fc in enumerate(curves)]
            if prop == "rotation_quaternion":
                q = Quaternion(v).normalized()
            elif prop == "rotation_axis_angle":
                q = Quaternion(v[1:], v[0])
            else:
                q = Euler(v, mode).to_quaternion()
            quats.append(tuple(q))
        for k in range(n - 1):
            speeds[k] += EL.angle_between(quats[k], quats[k + 1]) * fps
    return speeds


# --------------------------------------------------------------------------- UI


def _rigs(scene) -> list:
    return [o for o in scene.objects if o.type == "ARMATURE" and o.get(rig.PROP_RIG) and o.get("mfb_head_dna")]


def _armature(op, context):
    if op.armature:
        return bpy.data.objects.get(op.armature)
    arm = context.active_object
    if arm is None or not arm.get(rig.PROP_RIG):
        rigs = _rigs(context.scene)
        arm = rigs[0] if len(rigs) == 1 else arm
    return arm


def frame_range(s, scene) -> tuple[int, int]:
    return (scene.frame_start, scene.frame_end) if s.use_scene_range else (s.frame_start, s.frame_end)


class MFB_EyeLifeSettings(bpy.types.PropertyGroup):
    use_scene_range: BoolProperty(name="Scene Range", default=True,
                                  description="Add over the scene's frame range. Off: over the Start and End below")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the range")
    frame_end: IntProperty(name="End", default=250, description="Last frame of the range")
    blinks_per_minute: FloatProperty(name="Blinks per Minute", default=15.0, min=0.0, soft_max=40.0, max=120.0,
                                     description="How often the face blinks, on average (people blink some 10 to 20 "
                                                 "times a minute). 0: no blinks")
    eyes: EnumProperty(name="Eye Movement", items=EYES, default="SUBTLE",
                       description="Small eye jumps and slow drifts on top of where the eyes look")
    seed: IntProperty(name="Seed", default=0, min=0, description="Another number gives another take: other blink "
                                                                 "times and eye jumps")
    doubles: BoolProperty(name="Double Blinks", default=True,
                          description="Now and then, a second blink straight after the first")
    head_turns: BoolProperty(name="Blink on Head Turns", default=False,
                             description="Blink as the head starts a fast turn, the way people do (read from the "
                                         "neck and head bones' keys)")


class MFB_OT_eye_life_add(bpy.types.Operator):
    """Key natural blinks and small eye movements over the frame range on a track of their own, on top of the face's
    animation. Keys of an earlier Add inside the range are replaced"""
    bl_idname = "mfb.eye_life_add"
    bl_label = "Add Blink and Eye Life"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active one)", options={"SKIP_SAVE"})

    def execute(self, context):
        scene = context.scene
        s = scene.mfb_eye_life
        arm = _armature(self, context)
        start, end = frame_range(s, scene)
        why = problem(arm, start, end)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        fps = scene.render.fps / scene.render.fps_base
        try:
            busy = EL.busy_frames(own_blinks(arm, start, end), start)
        except Exception as exc:                # the head DNA missing or unreadable
            self.report({"ERROR"}, f"{arm.name}'s face rig doesn't run: {exc}")
            return {"CANCELLED"}
        turns = EL.turn_onsets(head_speeds(arm, start, end, fps), start, fps) if s.head_turns else []
        life = EL.add(start, end, fps, s.blinks_per_minute, s.eyes, s.seed, s.doubles, busy, turns)
        try:
            write(arm, life, start, end)
        except (RuntimeError, TypeError, AttributeError) as exc:
            # finished, so that the undo step is there to take back what was made
            self.report({"ERROR"}, f"Couldn't key Blink and Eye Life on {arm.name}: {exc}. Press Ctrl+Z to undo "
                                   f"what was keyed")
            return {"FINISHED"}
        scene.frame_set(scene.frame_current)
        try:
            rig.update_rig(arm, force=True)
        except rig.RigUpdateError as exc:
            self.report({"WARNING"}, f"Blink and Eye Life keyed on {arm.name}, but the rig then failed: {exc}")
            return {"FINISHED"}
        doubles = sum(b.double for b in life.blinks)
        notes = [f"{len(life.blinks)} blinks" + (f" ({doubles} double)" if doubles else ""),
                 f"{max(len(life.fixations) - 1, 0)} eye jumps"]
        if turns:
            notes.append(f"{sum(b.turn for b in life.blinks)} on head turns")
        if life.dropped:
            notes.append(f"{life.dropped} left out near the animation's own blinks")
        self.report({"INFO"}, f"Blink and Eye Life on {arm.name}, frames {start}-{end}, seed {s.seed}: "
                              f"{', '.join(notes)}. Mute or remove it in the Face Rig panel")
        return {"FINISHED"}


class MFB_OT_eye_life_remove(bpy.types.Operator):
    """Remove the character's Blink and Eye Life: its track and keys. The face's own animation stays"""
    bl_idname = "mfb.eye_life_remove"
    bl_label = "Remove Blink and Eye Life"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active one)", options={"SKIP_SAVE"})

    def execute(self, context):
        arm = _armature(self, context)
        if arm is None or arm.type != "ARMATURE" or not arm.get(rig.PROP_RIG):
            self.report({"ERROR"}, "Choose a character's rig: none is named, active or alone in the scene")
            return {"CANCELLED"}
        if arm.library is not None or arm.override_library is not None:
            self.report({"ERROR"}, f"{arm.name} comes from a linked file: its tracks can't change here")
            return {"CANCELLED"}
        if not remove(arm):
            self.report({"INFO"}, f"{arm.name} has no Blink and Eye Life to remove")
            return {"CANCELLED"}
        try:
            rig.update_rig(arm, force=True)
        except rig.RigUpdateError as exc:
            self.report({"WARNING"}, f"Removed Blink and Eye Life from {arm.name}; the rig then failed: {exc}")
            return {"FINISHED"}
        self.report({"INFO"}, f"Removed Blink and Eye Life from {arm.name}")
        return {"FINISHED"}


class MFB_PT_face_life(bpy.types.Panel):
    bl_label = "Blink and Eye Life"
    bl_idname = "MFB_PT_face_life"
    bl_parent_id = "MFB_PT_face"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return bool(_rigs(context.scene))

    def draw(self, context):
        layout = self.layout
        s = context.scene.mfb_eye_life
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(s, "use_scene_range")
        if not s.use_scene_range:
            col = layout.column(align=True)
            col.prop(s, "frame_start")
            col.prop(s, "frame_end")
        layout.prop(s, "blinks_per_minute")
        layout.prop(s, "eyes")
        layout.prop(s, "seed")
        col = layout.column(heading="Options")
        col.prop(s, "doubles")
        col.prop(s, "head_turns")
        for arm in _rigs(context.scene):
            box = layout.box()
            box.use_property_split = False
            row = box.row(align=True)
            row.label(text=arm.name, icon="ARMATURE_DATA")
            sub = row.row(align=True)
            sub.enabled = not rig.baked(arm)
            op = sub.operator("mfb.eye_life_add", text="Add", icon="ADD")
            op.armature = arm.name
            lay = layer(arm)
            if lay is not None:
                track = lay[0]
                row.prop(track, "mute", text="", icon="HIDE_ON" if track.mute else "HIDE_OFF", emboss=False)
                op = row.operator("mfb.eye_life_remove", text="", icon="X")
                op.armature = arm.name
                if lay[2] is not None:
                    r = lay[2].frame_range
                    box.label(text=f"{'Muted: ' if track.mute else ''}keys on frames {int(r[0])}-{int(r[1])}",
                              icon="INFO")


CLASSES = (MFB_EyeLifeSettings, MFB_OT_eye_life_add, MFB_OT_eye_life_remove, MFB_PT_face_life)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_eye_life = PointerProperty(type=MFB_EyeLifeSettings)


def unregister() -> None:
    del bpy.types.Scene.mfb_eye_life
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

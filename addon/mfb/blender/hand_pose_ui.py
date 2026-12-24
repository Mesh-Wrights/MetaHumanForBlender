"""Hand Poses: put a hand of the MetaHuman body in a pose from a list (fist, point, relaxed, a grip...) in one click.

A pose turns the 15 segment joints of a hand (core.hand_pose), from the hand's current pose by the Strength, on the
left hand, the right or both: the other hand gets the pose mirrored. Apply and Key also keys those joints' rotations
at the current frame. Only the segment joints turn: the body's live RigLogic moves the helper joints of the hand
from them (rig.update_body), as it does when the fingers are posed by hand, so the knuckles keep their shape.

Your own poses are kept in a JSON pose file (by default hand_poses.json in Blender's config folder, so every .blend
file has them): Save Pose stores the left or right hand there, Remove Pose takes one out, Export and Import copy
poses to and from another file, to share them. Saving and removing write the file at once: Undo doesn't bring a pose
back. Keyed poses go to Unreal with Export to Unreal's Body Animation.
"""
from __future__ import annotations

import os
import tempfile
import zlib
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from mathutils import Quaternion

from ..core import hand_pose as H
from . import keying, rig

FILE_NAME = "hand_poses.json"
BUILTIN, MINE = "B:", "U:"          # the start of a pose's id in the list: built in, or one of the pose file's
SIDE_ITEMS = (("LEFT", "Left", "Pose the left hand"),
              ("RIGHT", "Right", "Pose the right hand"),
              ("BOTH", "Both", "Pose both hands, the right one mirrored"))
_SIDES = {"LEFT": ("l",), "RIGHT": ("r",), "BOTH": ("l", "r")}
_HAND = {"l": "left", "r": "right"}

_file = {"key": None, "poses": [], "error": ""}     # the pose file last read: (path, mtime, size), its poses or error
_items: list = []                                   # the pose list's items: Blender needs them kept


class _Refused(Exception):
    """An operation that can't run: the message says why and what to do. Nothing was changed."""


# ------------------------------------------------------------------------------------------------ the pose file


def default_file() -> Path:
    """hand_poses.json in Blender's user config folder, under mfb."""
    return Path(bpy.utils.user_resource("CONFIG", path="mfb", create=False)) / FILE_NAME


def pose_file(context) -> Path:
    """The pose file the panel names, else the default one."""
    path = _st(context).file
    return Path(bpy.path.abspath(path)) if path.strip() else default_file()


def my_poses(path: Path) -> tuple[list[H.HandPose], str]:
    """(poses, error) of a pose file, read again only when it changed. No file: no poses, no error."""
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        key = (str(path), None, None)
    if key != _file["key"]:
        poses, error = [], ""
        if key[1] is not None:
            try:
                poses = H.from_json(path.read_text(encoding="utf-8"), path.name)
            except H.PoseFileError as exc:
                error = str(exc)
            except (OSError, UnicodeDecodeError) as exc:
                error = f"{path.name} can't be read: {exc}"
        _file.update(key=key, poses=poses, error=error)
    return _file["poses"], _file["error"]


def _write(path: Path, poses) -> None:
    """Write a pose file whole, or leave it as it was: into a new file next to it, then in its place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(H.to_json(poses))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    _file["key"] = None


def _mine_or_refuse(path: Path) -> list[H.HandPose]:
    """The pose file's poses, to change: _Refused when it can't be read, so it isn't written over."""
    poses, error = my_poses(path)
    if error:
        raise _Refused(f"{error}. Fix the file or pick another one, so it isn't written over")
    return list(poses)


# ------------------------------------------------------------------------------------------------ the pose list


def _number(pose_id: str) -> int:
    return zlib.crc32(pose_id.encode("utf-8")) & 0x7FFFFFFF        # the same for a pose wherever it is in the list


def _pose_items(self, context):
    global _items
    text = H.builtin_descriptions()
    items = [(BUILTIN + p.name, p.name, text.get(p.name, ""), p.icon, _number(BUILTIN + p.name))
             for p in H.builtin_poses()]
    if context is not None:
        mine, _ = my_poses(pose_file(context))
        items += [(MINE + p.name, p.name, f"Your pose, made on the {_HAND[p.side]} hand", "BOOKMARKS",
                   _number(MINE + p.name)) for p in mine]
    _items = items
    return items


def picked(context) -> H.HandPose | None:
    """The pose picked in the list, or None (a pose of the file that has gone since)."""
    st = _st(context)
    try:
        pose_id = st.pose
    except (TypeError, ValueError):
        return None
    if pose_id.startswith(BUILTIN):
        return next((p for p in H.builtin_poses() if BUILTIN + p.name == pose_id), None)
    mine, _ = my_poses(pose_file(context))
    return next((p for p in mine if MINE + p.name == pose_id), None)


def _pick(st, pose_id: str) -> None:
    try:
        st.pose = pose_id
    except TypeError:
        pass


class MFB_HandPoseState(bpy.types.PropertyGroup):
    pose: EnumProperty(name="Pose", items=_pose_items, description="The pose to apply")
    side: EnumProperty(name="Hand", items=SIDE_ITEMS, default="BOTH")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                            description="How far the hand goes from its current pose to the picked one: 1 gives the "
                                        "pose, 0.5 halfway")
    file: StringProperty(name="Pose File", subtype="FILE_PATH",
                         description="The JSON file your own poses are kept in. Empty: hand_poses.json in Blender's "
                                     "config folder, which every .blend file shares")
    status: StringProperty()


def _st(context) -> MFB_HandPoseState:
    return context.scene.mfb_hand


# ------------------------------------------------------------------------------------------------ the character


def _segments(side: str) -> list[str]:
    return [H.joint_name(j, side) for j in H.JOINTS]


def has_hands(obj) -> bool:
    """Whether an object is an armature with the segment joints of a MetaHuman body's hands."""
    if obj is None or obj.type != "ARMATURE":
        return False
    bones = obj.data.bones
    return all(n in bones for side in H.SIDES for n in _segments(side))


def hand_rig(context):
    """The character to pose: the active object if it has a MetaHuman body's hands (or a mesh of one), else the
    scene's only one."""
    active = context.active_object
    for obj in (active, active.parent if active is not None else None):
        if has_hands(obj):
            return obj
    rigs = [o for o in context.scene.objects if has_hands(o)]
    return rigs[0] if len(rigs) == 1 else None


def _check(context, arm) -> None:
    """Raise _Refused when this character's hands can't be posed now."""
    if arm is None:
        raise _Refused("Select a character assembled with a body (its armature, or one of its meshes)")
    if rig.baked(arm):
        raise _Refused(rig.baked_message(arm))
    if arm.get(rig.PROP_EDITING) == "body":
        raise _Refused(f"Finish editing the pose of {arm.name} in the Pose Editor first")
    if arm.mode == "EDIT":
        raise _Refused(f"{arm.name} is in Edit Mode: go to Pose Mode or Object Mode first")
    if arm.library is not None:
        raise _Refused(f"{arm.name} is linked from another file: make a library override of it first")


def rotation(pb) -> np.ndarray:
    """A pose bone's rotation (w, x, y, z), relative to its rest pose, whatever its rotation mode."""
    mode = pb.rotation_mode
    if mode == "QUATERNION":
        q = pb.rotation_quaternion.normalized() if pb.rotation_quaternion.magnitude > 1e-9 else Quaternion()
    elif mode == "AXIS_ANGLE":
        a, x, y, z = pb.rotation_axis_angle
        q = Quaternion((x, y, z), a) if (x, y, z) != (0.0, 0.0, 0.0) else Quaternion()
    else:
        q = pb.rotation_euler.to_quaternion()
    return np.array(tuple(q), np.float64)


def _rotation_path(pb) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(pb.rotation_mode,
                                                                                          "rotation_euler")


def set_rotation(pb, q) -> None:
    """Give a pose bone a rotation in its own rotation mode: an Euler one the nearest to the one it has, a quaternion
    on the side of the one it has, so keys between them take the short way."""
    q = Quaternion(tuple(float(v) for v in q))
    mode = pb.rotation_mode
    if mode == "QUATERNION":
        if q.dot(pb.rotation_quaternion) < 0:
            q.negate()
        pb.rotation_quaternion = q
    elif mode == "AXIS_ANGLE":
        axis, a = q.to_axis_angle()
        pb.rotation_axis_angle = (a, *axis)
    else:
        pb.rotation_euler = q.to_euler(mode, pb.rotation_euler)


def rest_frames(arm) -> dict[str, np.ndarray]:
    """{segment joint name: its rest frame (3x3) in the armature's space} of both hands."""
    bones = arm.data.bones
    return {n: np.array(bones[n].matrix_local.to_3x3().normalized()) for side in H.SIDES for n in _segments(side)}


def _animated(arm, names) -> list[str]:
    """Of these bones, those whose rotation the armature's action keys: a frame change puts that back."""
    ad = arm.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    if fcurves is None:
        return []
    paths = {fc.data_path for fc in fcurves}
    return [n for n in names
            if any(f'pose.bones["{n}"].{p}' in paths for p in ("rotation_quaternion", "rotation_euler",
                                                                 "rotation_axis_angle"))]


def apply_pose(context, arm, pose: H.HandPose, sides, strength: float, key: bool) -> tuple[int, list[str]]:
    """Put the hands `sides` ("l", "r") of `arm` in `pose`, `strength` of the way from their pose now, and key their
    segment joints' rotations at the current frame when `key`. Gives (joints turned, warnings). Raises _Refused,
    changing nothing, when it can't."""
    _check(context, arm)
    missing = [n for side in sides for n in _segments(side) if n not in arm.pose.bones]
    if missing:
        raise _Refused(f"{arm.name} has no {', '.join(missing[:3])}{' and more' if len(missing) > 3 else ''}: "
                       f"hand poses need the joints of a MetaHuman body's hands")
    why = keying.problem(arm, [n for side in sides for n in _segments(side)], strips=False) if key else ""
    if why:
        raise _Refused(why)
    rest = rest_frames(arm)
    pbs = arm.pose.bones
    target = {}
    for side in sides:
        target.update(H.for_side(pose, side, rest))
    current = {n: rotation(pbs[n]) for n in target}
    new = H.blend(current, target, strength)
    frame = context.scene.frame_current
    for n, q in new.items():
        set_rotation(pbs[n], q)
    if key:
        for n in new:
            pbs[n].keyframe_insert(_rotation_path(pbs[n]), frame=frame, group=n)
    warnings = []
    if not key:
        animated = _animated(arm, list(new))
        if animated:
            warnings.append(f"{len(animated)} of these joints have keys, which come back on the next frame change: "
                            f"use Apply and Key to keep the pose")
    if arm.get(rig.PROP_BODY_RIG) and arm.get(rig.PROP_BODY_DNA):
        try:
            rig.update_body(arm, force=True)            # the helper joints follow at once
        except Exception as exc:  # the pose is set: the rig's own problem is told, not undone
            warnings.append(f"The body rig didn't run, so the hand's helper joints didn't follow: {exc}")
    else:
        warnings.append(f"{arm.name} has no live body rig, so the hand's helper joints don't follow the fingers: "
                        f"assemble the character with its body DNA for them")
    arm.update_tag()
    return len(new), warnings


# ------------------------------------------------------------------------------------------------ operators


def _hands_text(sides) -> str:
    return "both hands" if len(sides) == 2 else f"the {_HAND[sides[0]]} hand"


class MFB_OT_hand_pose_apply(bpy.types.Operator):
    """Put the hand in the picked pose, from its current pose by the Strength. Only the finger joints turn: the body
    rig moves the hand's helper joints"""
    bl_idname = "mfb.hand_pose_apply"
    bl_label = "Apply"
    bl_options = {"REGISTER", "UNDO"}

    key: BoolProperty(name="Key", default=False, options={"SKIP_SAVE"},
                      description="Also key the finger joints' rotations at the current frame")

    @classmethod
    def description(cls, context, props):
        if props.key:
            return ("Put the hand in the picked pose, from its current pose by the Strength, and key the finger "
                    "joints' rotations at the current frame")
        return None

    @classmethod
    def poll(cls, context):
        return hand_rig(context) is not None

    def execute(self, context):
        st, arm = _st(context), hand_rig(context)
        pose = picked(context)
        try:
            if pose is None:
                raise _Refused("Pick a pose in the list first")
            sides = _SIDES[st.side]
            count, warnings = apply_pose(context, arm, pose, sides, st.strength, self.key)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        strength = "" if st.strength >= 1.0 else f" at {round(st.strength * 100)}%"
        keyed = f", keyed at frame {context.scene.frame_current}" if self.key else ""
        st.status = f"{pose.name} on {_hands_text(sides)} of {arm.name}{strength}{keyed}"
        self.report({"INFO"}, st.status + f" ({count} finger joints)")
        for text in warnings:
            self.report({"WARNING"}, text)
        return {"FINISHED"}


class MFB_OT_hand_pose_save(bpy.types.Operator):
    """Save the hand's pose as one of your poses, in the pose file: the other hand gets it mirrored"""
    bl_idname = "mfb.hand_pose_save"
    bl_label = "Save Pose"
    bl_options = {"REGISTER"}

    name: StringProperty(name="Name", default="My Pose", description="The pose's name in the list. One of your "
                                                                     "poses with this name is replaced")
    hand: EnumProperty(name="Hand", items=SIDE_ITEMS[:2], default="LEFT", description="The hand whose pose is saved")

    @classmethod
    def poll(cls, context):
        return hand_rig(context) is not None

    def invoke(self, context, event):
        self.hand = "RIGHT" if _st(context).side == "RIGHT" else "LEFT"
        return context.window_manager.invoke_props_dialog(self, width=320)

    def execute(self, context):
        st, arm = _st(context), hand_rig(context)
        name, side = self.name.strip(), _SIDES[self.hand][0]
        try:
            if arm is None:
                raise _Refused("Select a character assembled with a body (its armature, or one of its meshes)")
            if not name:
                raise _Refused("Give the pose a name")
            if name.casefold() in {p.name.casefold() for p in H.builtin_poses()}:
                raise _Refused(f"{name} is a built-in pose: give yours another name")
            missing = [n for n in _segments(side) if n not in arm.pose.bones]
            if missing:
                raise _Refused(f"{arm.name} has no {', '.join(missing[:3])}: hand poses need the joints of a "
                               f"MetaHuman body's hands")
            path = pose_file(context)
            mine = _mine_or_refuse(path)
            # The hand as it shows, as the body rig reads it (rig.joint_rotation): a joint's own rotation, and what the
            # Finger Controls' sliders turn it after that, or the pose the Body Animation Controls give it. The
            # joint's own rotation alone holds none of those: the pose saved would be another hand.
            joints = {b: arm.pose.bones[H.joint_name(b, side)] for b in H.JOINTS}
            pose = H.HandPose(name, side, {b: tuple(rig.joint_rotation(arm, pb)) for b, pb in joints.items()})
            turned = any(H.angle(pose.rotations[b], rotation(pb)) > 0.01 for b, pb in joints.items())
            poses, added, _ = H.merge(mine, [pose])
            try:
                _write(path, poses)
            except OSError as exc:
                raise _Refused(f"{path} can't be written: {exc}") from None
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _pick(st, MINE + pose.name)
        st.status = f"{'Saved' if added else 'Replaced'} {name} ({_HAND[side]} hand) in {path.name}"
        # Apply turns the joints themselves, and the controls turn them further
        note = (f". It is the hand as it shows, with what the controls of {arm.name} turn its fingers: applied to a "
                f"hand whose controls still turn them, both add up") if turned else ""
        self.report({"INFO"}, f"{st.status} ({path}){note}")
        return {"FINISHED"}


class MFB_OT_hand_pose_remove(bpy.types.Operator):
    """Remove the picked pose of yours from the pose file. Undo doesn't bring it back"""
    bl_idname = "mfb.hand_pose_remove"
    bl_label = "Remove Pose"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        pose = picked(context)
        return pose is not None and not pose.builtin

    def invoke(self, context, event):
        pose = picked(context)
        return context.window_manager.invoke_confirm(
            self, event, title="Remove Pose", icon="WARNING", confirm_text="Remove",
            message=f"Remove {pose.name} from {pose_file(context).name}? Undo doesn't bring it back")

    def execute(self, context):
        st, pose = _st(context), picked(context)
        path = pose_file(context)
        try:
            if pose is None or pose.builtin:
                raise _Refused("Pick one of your poses: built-in poses can't be removed")
            mine = _mine_or_refuse(path)
            kept = [p for p in mine if p.name != pose.name]
            try:
                _write(path, kept)
            except OSError as exc:
                raise _Refused(f"{path} can't be written: {exc}") from None
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _pick(st, BUILTIN + H.builtin_poses()[0].name)
        st.status = f"Removed {pose.name} from {path.name}"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_hand_pose_export(bpy.types.Operator):
    """Write your poses to a JSON file, to share them"""
    bl_idname = "mfb.hand_pose_export"
    bl_label = "Export Poses"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        self.filepath = "hand_poses.json"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = _st(context)
        target = Path(bpy.path.abspath(self.filepath))
        if target.suffix.lower() != ".json":
            target = target.with_suffix(".json")
        source = pose_file(context)
        try:
            mine = _mine_or_refuse(source)
            if not mine:
                raise _Refused(f"You have no poses of your own in {source.name} yet: save one with Save Pose")
            if target.resolve() == source.resolve():
                raise _Refused(f"{target.name} is the pose file itself: pick another file")
            try:
                _write(target, mine)
            except OSError as exc:
                raise _Refused(f"{target} can't be written: {exc}") from None
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.status = f"Exported {len(mine)} poses to {target.name}"
        self.report({"INFO"}, f"{st.status} ({target})")
        return {"FINISHED"}


class MFB_OT_hand_pose_import(bpy.types.Operator):
    """Add the poses of a JSON pose file to yours: a pose of yours with the same name is replaced"""
    bl_idname = "mfb.hand_pose_import"
    bl_label = "Import Poses"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = _st(context)
        source, path = Path(bpy.path.abspath(self.filepath)), pose_file(context)
        try:
            try:
                new = H.from_json(source.read_text(encoding="utf-8"), source.name)
            except (OSError, UnicodeDecodeError) as exc:
                raise _Refused(f"{source.name} can't be read: {exc}") from None
            except H.PoseFileError as exc:
                raise _Refused(str(exc)) from None
            if not new:
                raise _Refused(f"{source.name} has no poses")
            builtin = {p.name.casefold() for p in H.builtin_poses()}
            clash = [p.name for p in new if p.name.casefold() in builtin]
            if clash:
                raise _Refused(f"{source.name} has poses named as built-in ones ({', '.join(clash[:3])}): rename "
                               f"them in the file first")
            if source.exists() and path.exists() and source.resolve() == path.resolve():
                raise _Refused(f"{source.name} is the pose file itself: its poses are in the list already")
            poses, added, replaced = H.merge(_mine_or_refuse(path), new)
            try:
                _write(path, poses)
            except OSError as exc:
                raise _Refused(f"{path} can't be written: {exc}") from None
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.status = f"Imported {len(new)} poses from {source.name}: {added} new, {replaced} replaced"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_PT_hand_pose(bpy.types.Panel):
    bl_label = "Hand Poses"
    bl_idname = "MFB_PT_hand_pose"
    bl_ui_units_x = 16          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, arm = _st(context), hand_rig(context)
        layout = self.layout
        if arm is None:
            layout.label(text="Select a character assembled with a body")
            return
        layout.label(text=arm.name, icon="OUTLINER_OB_ARMATURE")
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.prop(st, "pose", expand=True)
        layout.row(align=True).prop(st, "side", expand=True)
        layout.prop(st, "strength", slider=True)
        row = layout.row(align=True)
        row.operator("mfb.hand_pose_apply", text="Apply", icon="HAND").key = False
        row.operator("mfb.hand_pose_apply", text="Apply and Key", icon="KEY_HLT").key = True
        row = layout.row(align=True)
        row.operator("mfb.hand_pose_save", icon="ADD")
        row.operator("mfb.hand_pose_remove", text="Remove", icon="REMOVE")
        box = layout.box()
        box.prop(st, "file", text="")
        if not st.file.strip():
            box.label(text=f"Your poses: {FILE_NAME} in Blender's config folder", icon="FILE")
        _, error = my_poses(pose_file(context))
        if error:
            box.label(text=error, icon="ERROR")
        row = box.row(align=True)
        row.operator("mfb.hand_pose_import", icon="IMPORT")
        row.operator("mfb.hand_pose_export", icon="EXPORT")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_HandPoseState, MFB_OT_hand_pose_apply, MFB_OT_hand_pose_save, MFB_OT_hand_pose_remove,
           MFB_OT_hand_pose_export, MFB_OT_hand_pose_import, MFB_PT_hand_pose)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hand = PointerProperty(type=MFB_HandPoseState)


def unregister():
    del bpy.types.Scene.mfb_hand
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

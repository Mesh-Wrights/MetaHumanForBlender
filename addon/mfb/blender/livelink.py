"""Live Link Face Import: key an iPhone face recording (the CSV file of Epic's Live Link Face app) on a character.

core/livelink.py reads the file, resamples it to the scene's frame rate and maps its ARKit values to the MetaHuman raw
controls. Here they are keyed on the face root's raw attributes, as Key Face and the Expression Editor's
range-of-motion animation key them, one key per frame, and the face is set to Raw Attributes so that they drive it.
The head turn is keyed on the neck and head bones (on a split skeleton, the body's, which the head's follow). Keys
of those channels inside the take's frames are replaced; the ones outside them stay.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Matrix

from ..core import livelink as LL
from . import keying, rig
from .build import FOLLOW

GROUP = rig.FACE_ROOT                   # the F-curve group of the raw attributes, as Key Face's
_LINEAR = None


def _linear() -> int:
    global _LINEAR
    if _LINEAR is None:
        _LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    return _LINEAR


def _fcurve(arm, owner, prop: str, index: int, group: str, frame: int):
    """The F-curve of `owner`'s `prop` (a pose bone of `arm`) in `arm`'s own action: made with a key at `frame` the
    way Blender keys it (the action and its slot too, when there is none yet)."""
    owner.keyframe_insert(prop, index=index, frame=frame, group=group)
    ad = arm.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None))
    path = owner.path_from_id(prop) if not prop.startswith("[") else owner.path_from_id() + prop
    fc = fcurves.find(path, index=max(index, 0)) if fcurves is not None else None
    if fc is None:
        raise RuntimeError(f"no F-curve for {path}")
    return fc


def _put(fc, frames: np.ndarray, values: np.ndarray) -> None:
    """Key the values on the frames, linear in between, in place of the curve's keys from the first frame to the last.
    A curve that doesn't change gets a key at each end."""
    pts = fc.keyframe_points
    first, last = float(frames[0]) - 0.5, float(frames[-1]) + 0.5
    for i in range(len(pts) - 1, -1, -1):
        if first <= pts[i].co[0] <= last:
            pts.remove(pts[i], fast=True)
    if len(values) > 1 and float(values.max() - values.min()) <= 1e-7:
        frames, values = frames[[0, -1]], values[[0, -1]]
    n, start = len(frames), len(pts)
    pts.add(n)
    co = np.empty(2 * (start + n), np.float32)
    pts.foreach_get("co", co)
    co[2 * start::2], co[2 * start + 1::2] = frames, values
    pts.foreach_set("co", co)
    interp = np.empty(start + n, np.int32)
    pts.foreach_get("interpolation", interp)
    interp[start:] = _linear()
    pts.foreach_set("interpolation", interp)
    fc.update()


def head_bones(arm) -> dict:
    """bone name -> (armature, pose bone) that holds the head turn's share for that bone: the character's own, or on a
    split skeleton the body's that it follows."""
    out = {}
    for name, _ in LL.HEAD_SHARE:
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        follow = next((c for c in pb.constraints if c.name.startswith(FOLLOW) and c.type == "COPY_TRANSFORMS"
                       and c.target is not None and c.target.type == "ARMATURE"), None)
        if follow is not None and follow.target.pose.bones.get(follow.subtarget or name) is not None:
            out[name] = (follow.target, follow.target.pose.bones[follow.subtarget or name])
        else:
            out[name] = (arm, pb)
    return out


def _rotation_channels(pb, turns: np.ndarray) -> tuple[str, np.ndarray]:
    """The pose bone's rotation property for its rotation mode, and its values per frame (frames x channels) for the
    rotations in its own axes: Euler angles kept continuous, quaternions on one side."""
    mode = pb.rotation_mode
    if mode == "QUATERNION":
        out, prev = [], None
        for m in turns:
            q = Matrix(m.tolist()).to_quaternion()
            if prev is not None:
                q.make_compatible(prev)
            out.append(tuple(q))
            prev = q
        return "rotation_quaternion", np.array(out)
    if mode == "AXIS_ANGLE":
        out = []
        for m in turns:
            axis, angle = Matrix(m.tolist()).to_quaternion().to_axis_angle()
            out.append((angle, *axis))
        return "rotation_axis_angle", np.array(out)
    out, prev = [], None
    for m in turns:
        e = Matrix(m.tolist()).to_euler(mode, prev) if prev is not None else Matrix(m.tolist()).to_euler(mode)
        out.append(tuple(e))
        prev = e
    return "rotation_euler", np.array(out)


def problem(arm) -> str:
    """Why the take can't go on this armature, or ""."""
    if arm is None or arm.type != "ARMATURE" or not arm.get(rig.PROP_RIG):
        return "Choose a character's rig: none is named, active or alone in the scene"
    if not arm.get("mfb_head_dna"):
        return f"{arm.name} has no face rig: use the head rig's row in the Face Rig panel"
    if rig.baked(arm):
        return rig.baked_message(arm)
    if arm.pose.bones.get(rig.FACE_ROOT) is None:
        return f"{arm.name} has no {rig.FACE_ROOT} bone to hold the face's raw attributes"
    if arm.get(rig.PROP_EDITING) == "head":
        return f"{arm.name}: finish editing the pose in the Pose Editor first"
    for owner in {arm, *(o for o, _ in head_bones(arm).values())}:
        for idb in (owner, owner.data):
            if idb.library is not None or idb.override_library is not None:
                return f"{owner.name} comes from a linked file: keys can't go on it here"
    return keying.action_problem(arm)


def key_take(arm, frames: np.ndarray, raw: dict, turns: dict) -> int:
    """Key the raw attributes (attribute name -> values) on the face root and the turns (bone name -> (n, 3, 3)
    rotations in its own axes) on the head bones, on `frames`. Gives how many channels were keyed."""
    root = arm.pose.bones[rig.FACE_ROOT]
    first = int(frames[0])
    count = 0
    for attr, values in raw.items():
        root[attr] = float(values[0])
        _put(_fcurve(arm, root, f'["{attr}"]', -1, GROUP, first), frames, values.astype(np.float32))
        count += 1
    bones = head_bones(arm)
    for name, mats in turns.items():
        owner, pb = bones[name]
        prop, values = _rotation_channels(pb, mats)
        for i in range(values.shape[1]):
            _put(_fcurve(owner, pb, prop, i, pb.name, first), frames, values[:, i].astype(np.float32))
            count += 1
    return count


def _armature(op, context):
    if op.armature:
        return bpy.data.objects.get(op.armature)
    arm = context.active_object
    if arm is None or not arm.get(rig.PROP_RIG):
        rigs = [o for o in context.scene.objects if o.type == "ARMATURE" and o.get(rig.PROP_RIG)
                and o.get("mfb_head_dna")]
        arm = rigs[0] if len(rigs) == 1 else arm
    return arm


RATES = (("0", "Auto", "From the highest frame number in the file's timecode (60 fps for a take that stays within "
                       "one second, which doesn't show its rate)"),
         ("24", "24 fps", ""), ("25", "25 fps", ""), ("30", "30 fps", ""), ("50", "50 fps", ""), ("60", "60 fps", ""))


class MFB_OT_live_link_face_import(bpy.types.Operator):
    """Key a Live Link Face recording (the .csv file the iPhone app saves with a take) on the character's face: the
    expressions on its raw attributes, the head turn on the neck and head bones"""
    bl_idname = "mfb.live_link_face_import"
    bl_label = "Import Live Link Face"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.csv", options={"HIDDEN"})
    armature: StringProperty(description="The character's armature (default: the active one)", options={"SKIP_SAVE"})
    start_frame: IntProperty(name="Start Frame", default=1,
                             description="The frame the take's first sample goes on")
    head: BoolProperty(name="Head Turn", default=True,
                       description="Key the head turn on the neck_01, neck_02 and head bones")
    eyes: BoolProperty(name="Eyes", default=True, description="Key where the eyes look. Off: the eyes look ahead, "
                                                              "or play the keys their own look controls have")
    use_neutral: BoolProperty(name="Neutral", default=False,
                              description="Take the face at rest, at the Neutral Frame, off the whole take, so a face "
                                          "that rests slightly open doesn't stay open")
    neutral_frame: IntProperty(name="Neutral Frame", default=1,
                               description="A scene frame of the take where the face is at rest")
    smooth: IntProperty(name="Smooth", default=0, min=0, soft_max=5, max=30,
                        description="Average each frame with this many frames on each side, to take out jitter "
                                    "(0: off)")
    brows: FloatProperty(name="Brows", default=1.0, min=0.0, soft_max=2.0, max=5.0,
                         description="How strongly the brows move")
    eyelids: FloatProperty(name="Eyes", default=1.0, min=0.0, soft_max=2.0, max=5.0,
                           description="How strongly the eyelids and cheeks around the eyes move (not where the eyes "
                                       "look)")
    mouth: FloatProperty(name="Mouth", default=1.0, min=0.0, soft_max=2.0, max=5.0,
                         description="How strongly the lips, cheeks, nose and tongue move")
    jaw: FloatProperty(name="Jaw", default=1.0, min=0.0, soft_max=2.0, max=5.0,
                       description="How strongly the jaw moves")
    mirror: BoolProperty(name="Mirror", default=False,
                         description="Swap left and right, for a take that comes out mirrored")
    timecode_rate: EnumProperty(name="Timecode Rate", items=RATES, default="0",
                                description="The frames per second the file's timecode counts")
    fit_range: BoolProperty(name="Set Frame Range", default=True,
                            description="Set the scene's frame range to the take's frames")
    mapping_file: StringProperty(name="Mapping File", subtype="FILE_PATH",
                                 description="A JSON table from the ARKit names to the MetaHuman controls (Save "
                                             "Mapping File writes the built-in one to start from). Empty: the "
                                             "built-in table")

    def invoke(self, context, event):
        if not self.properties.is_property_set("start_frame"):
            self.start_frame = context.scene.frame_start
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "start_frame")
        col = layout.column(heading="Bring")
        col.prop(self, "head")
        col.prop(self, "eyes")
        col = layout.column(heading="Neutral")
        row = col.row(align=True)
        row.prop(self, "use_neutral", text="")
        sub = row.row()
        sub.active = self.use_neutral
        sub.prop(self, "neutral_frame", text="")
        layout.prop(self, "smooth")
        col = layout.column(align=True, heading="Strength")
        for prop in ("brows", "eyelids", "mouth", "jaw"):
            col.prop(self, prop)
        layout.prop(self, "mirror")
        layout.prop(self, "fit_range")
        layout.prop(self, "timecode_rate")
        layout.prop(self, "mapping_file")

    def execute(self, context):
        arm = _armature(self, context)
        why = problem(arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        scene = context.scene
        fps = scene.render.fps / scene.render.fps_base
        try:
            take = LL.read_take(bpy.path.abspath(self.filepath), int(self.timecode_rate))
            mapping = LL.load_mapping(Path(bpy.path.abspath(self.mapping_file))) if self.mapping_file else None
        except LL.LiveLinkError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        n = LL.frame_count(take, fps)
        frames = self.start_frame + np.arange(n, dtype=np.float64)
        if self.use_neutral and not frames[0] <= self.neutral_frame <= frames[-1]:
            self.report({"ERROR"}, f"Neutral Frame {self.neutral_frame} is outside the take, which goes on frames "
                                   f"{int(frames[0])}-{int(frames[-1])}: choose a frame between them")
            return {"CANCELLED"}

        values = LL.smooth(LL.resample(take, fps), self.smooth)
        if self.mirror:
            values = LL.mirror(values)
        if self.use_neutral:
            values = LL.neutralise(values, self.neutral_frame - self.start_frame)
        strengths = {"brows": self.brows, "eyes": self.eyelids, "mouth": self.mouth, "jaw": self.jaw}
        try:
            known = set(rig.runtime(arm, "head").raw_attrs)
        except Exception as exc:                # the head DNA missing or unreadable
            self.report({"ERROR"}, f"{arm.name}'s face rig doesn't run: {exc}")
            return {"CANCELLED"}
        raw = LL.to_raw(values, mapping, eyes=self.eyes, strengths=strengths)
        unknown = sorted(a for a in raw if a not in known)
        raw = {a: v for a, v in raw.items() if a in known}
        if not raw:
            self.report({"ERROR"}, f"None of the controls the mapping names is a raw control of {arm.name}'s face: "
                                   f"{', '.join(unknown[:3])} ...")
            return {"CANCELLED"}
        turns = {}
        if self.head:
            bones = head_bones(arm)
            rests = {name: np.array(owner.data.bones[pb.name].matrix_local.to_3x3())
                     for name, (owner, pb) in bones.items()}
            turns = LL.bone_turns(values, rests)
            why = next(filter(None, (keying.problem(owner, [pb.name]) for owner, pb in bones.values())), "")
            if why:
                self.report({"ERROR"}, f"{why}, or turn Head Turn off")
                return {"CANCELLED"}

        try:
            rig.drop_seed_keys(arm)             # first: it knows them by every attribute having its one key
            count = key_take(arm, frames, raw, turns)
            rig.face_to_take(arm)
        except (RuntimeError, TypeError, AttributeError) as exc:
            # finished, so that the undo step is there to take back what was keyed
            self.report({"ERROR"}, f"Couldn't key the whole take on {arm.name}: {exc}. Press Ctrl+Z to undo what "
                                   f"was keyed")
            return {"FINISHED"}
        if self.fit_range:
            scene.frame_start, scene.frame_end = int(frames[0]), int(frames[-1])
        scene.frame_set(scene.frame_current)
        rig.update_rig(arm, force=True)

        notes = [f"{take.sample_rate:.0f} samples/s, {take.timecode_rate} fps timecode"]
        if take.rate_assumed:
            notes.append(f"the take stays within one second, which doesn't show its timecode rate: "
                         f"{take.timecode_rate} fps is assumed, set Timecode Rate if it plays too fast or too slow")
        if take.dropped:
            notes.append(f"{take.dropped} dropped sample{'s' if take.dropped != 1 else ''} filled in "
                         f"(longest gap {take.longest_gap:.2f} s)")
        if take.skipped or take.reordered:
            notes.append(f"{take.skipped + take.reordered} unreadable or repeated lines left out")
        if take.missing:
            notes.append(f"no column for {', '.join(take.missing[:3])}{' ...' if len(take.missing) > 3 else ''} "
                         f"(read as 0)")
        if unknown:
            notes.append(f"not on this face: {', '.join(unknown[:3])}{' ...' if len(unknown) > 3 else ''}")
        if self.head and not turns:
            notes.append("no neck or head bone for the head turn")
        self.report({"WARNING"} if (take.missing or unknown or take.rate_assumed) else {"INFO"},
                    f"Keyed {Path(self.filepath).name} on {arm.name}: {count} channels, frames "
                    f"{int(frames[0])}-{int(frames[-1])} at {fps:g} fps; face set to Raw Attributes "
                    f"({'; '.join(notes)})")
        return {"FINISHED"}


class MFB_OT_live_link_face_mapping(bpy.types.Operator):
    """Write the built-in table from the ARKit names to the MetaHuman controls to a JSON file, to edit and choose as
    the Mapping File of Import Live Link Face"""
    bl_idname = "mfb.live_link_face_mapping"
    bl_label = "Save Mapping File"

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "live_link_face_mapping.json"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        path = Path(bpy.path.abspath(self.filepath))
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            path.write_text(LL.dump_mapping(), encoding="utf-8")
        except OSError as exc:
            self.report({"ERROR"}, f"Couldn't write {path.name}: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Wrote the Live Link Face mapping to {path}")
        return {"FINISHED"}


CLASSES = (MFB_OT_live_link_face_import, MFB_OT_live_link_face_mapping)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Body Motion Retarget: play a Mixamo, BVH or mocap clip on a MetaHuman body.

Import the clip with Blender's own importer (File > Import > Motion Capture (.bvh) or FBX), pick its armature as the
Source and the character as the Target. A bone map pairs the body's joints with the clip's bones: a preset (Mixamo,
BVH (CMU), Rokoko, Unreal Mannequin), picked to fit the clip's names when the Source is picked, edited row by row, and
saved to or loaded from a JSON file. Match Rest Pose shows the body in the clip's rest pose; Retarget keys the clip's
frames on the body's joints (core.retarget says how). Only the body's main joints get keys: the twist and corrective
joints follow them through the live body rig (rig.PROP_BODY_RIG), as for any body pose.

The keys go into the character's own action (one is made if it has none), on the frames the clip's action has; keys
of the same joints on those frames are replaced, every other key stays. The clip is read from its action's F-curves
(constraints, drivers and NLA tracks on the clip aren't). The body's animation plays in Blender; Export to Unreal
writes the character FBX without it.
"""
from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Matrix

from ..core import retarget as R
from ..core.skeleton import euler_to_matrix
from . import keying, rig

CUSTOM = "CUSTOM"
_PRESETS = R.presets()
_PRESET_ITEMS = [(k, name, text) for k, (name, text, _) in _PRESETS.items()] + [
    (CUSTOM, "Custom", "A map of your own: loaded from a JSON file, or edited row by row")]
_LINEAR = None
_busy = False                   # a map being filled: the properties' updates don't fill it again


class _Refused(Exception):
    """The retarget can't run; nothing was changed."""


def _is_body(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and bool(obj.get(rig.PROP_BODY_DNA))


def _is_clip(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and not obj.get(rig.PROP_BODY_DNA) and not obj.get(rig.PROP_RIG)


# --------------------------------------------------------------------------- the map


def _st(context):
    return context.scene.mfb_retarget


def target_rig(context):
    """The character picked as Target; with none picked, the active object if it is one (or a mesh of one), else the
    scene's only one."""
    picked = _st(context).target
    if picked is not None:
        return picked if _is_body(picked) and context.scene.objects.get(picked.name) == picked else None
    active = context.active_object
    for obj in (active, active.parent if active is not None else None):
        if _is_body(obj):
            return obj
    rigs = [o for o in context.scene.objects if _is_body(o)]
    return rigs[0] if len(rigs) == 1 else None


def body_joints(arm) -> list[str]:
    """The names of the character's body joints a clip turns (core.retarget.body_joints), in the DNA's order: those
    its armature has."""
    rt = rig.runtime(arm, "body")
    d = rt.dna.definition
    driven = rt.rig.driven_joints()
    bones = arm.data.bones
    return [d.joint_names[j] for j in R.body_joints(d.joint_names, d.joint_parents, driven)
            if d.joint_names[j] in bones]


def _fill(context, candidates: dict | None = None) -> None:
    """Fill the map's rows, one per body joint of the Target: from `candidates` ({joint: [bone names]}, the first
    of the Source's bones found wins, by core.retarget.norm), or, without, from the rows as they are."""
    global _busy
    st, arm, src = _st(context), target_rig(context), _st(context).source
    if candidates is None:
        candidates = {row.joint: [row.bone] for row in st.bones if row.bone}
    try:
        joints = body_joints(arm) if arm is not None else [row.joint for row in st.bones] or list(candidates)
    except Exception:                               # the body DNA can't be read: keep the rows
        joints = [row.joint for row in st.bones] or list(candidates)
    if _is_clip(src):
        found = R.auto_map(candidates, [b.name for b in src.data.bones], joints)
    else:
        found = {j: c[0] for j, c in candidates.items() if c}
    _busy = True
    try:
        st.bones.clear()
        for j in joints:
            row = st.bones.add()
            row.joint, row.bone = j, found.get(j, "")
        st.index = min(st.index, max(len(st.bones) - 1, 0))
    finally:
        _busy = False


def _on_preset(self, context):
    if not _busy and self.preset != CUSTOM:
        _fill(context, _PRESETS[self.preset][2])


def _on_source(self, context):
    """A new clip: the preset that fits its names best, or the map as it is if none maps its hips."""
    if _busy:
        return
    src, arm = self.source, target_rig(context)
    best = None
    if _is_clip(src):
        joints = [row.joint for row in self.bones]
        if not joints and arm is not None:
            try:
                joints = body_joints(arm)
            except Exception:
                joints = []
        joints = joints or sorted({j for _, _, bones in _PRESETS.values() for j in bones})
        best = R.best_preset(_PRESETS, [b.name for b in src.data.bones], joints)
    if best is not None and best != self.preset:
        self.preset = best                          # fills it (_on_preset)
    elif best is not None:
        _fill(context, _PRESETS[best][2])
    else:
        _fill(context)


def _on_target(self, context):
    if not _busy:
        _fill(context, None if len(self.bones) else
              (_PRESETS[self.preset][2] if self.preset != CUSTOM else {}))


class MFB_RetargetBone(bpy.types.PropertyGroup):
    joint: StringProperty(name="Joint", description="The body joint")
    bone: StringProperty(name="Clip Bone", description="The clip's bone this joint follows. Empty: none")


class MFB_RetargetState(bpy.types.PropertyGroup):
    source: PointerProperty(type=bpy.types.Object, name="Source", poll=lambda s, o: _is_clip(o), update=_on_source,
                            description="The clip's armature, imported with File > Import > Motion Capture (.bvh) "
                                        "or FBX (.fbx)")
    target: PointerProperty(type=bpy.types.Object, name="Target", poll=lambda s, o: _is_body(o), update=_on_target,
                            description="The character that plays the clip. Empty: the active one, or the only one")
    preset: EnumProperty(name="Bone Map", items=_PRESET_ITEMS, update=_on_preset,
                         description="Which names the clip's bones have. Picking one fills the map")
    bones: CollectionProperty(type=MFB_RetargetBone)
    index: IntProperty()
    unmapped_only: BoolProperty(name="Unmapped Only", description="List only the joints without a clip bone")
    fingers: BoolProperty(name="Fingers and Toes", default=True,
                          description="Key the fingers and toes too. Off: they keep the pose they have")
    scale_root: BoolProperty(name="Scale Root Motion", default=True,
                             description="Scale the hips' motion by the legs' length, so the feet don't slide on a "
                                         "taller or shorter body")
    feet: BoolProperty(name="Keep Feet on Ground", default=True,
                       description="Set the hips' height on each frame so the lowest foot is as high above the floor "
                                   "as the clip's, scaled")
    status: StringProperty()


def _mapping(st, src) -> tuple[dict[str, str], list[str]]:
    """({joint: clip bone} of the rows whose bone the Source has, [rows naming a bone the Source doesn't have])."""
    bones = src.data.bones if src is not None else {}
    ok, missing = {}, []
    for row in st.bones:
        if row.bone in bones:
            ok[row.joint] = row.bone
        elif row.bone:
            missing.append(row.joint)
    return ok, missing


def _some(names, most: int = 4) -> str:
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# --------------------------------------------------------------------------- reading the skeletons


def _skeleton(obj) -> tuple[list[str], R.Rig]:
    """(bone names, Rig) of an armature object: its bones at rest and its world matrix."""
    bones = obj.data.bones
    names = [b.name for b in bones]
    index = {n: i for i, n in enumerate(names)}
    parents = [index[b.parent.name] if b.parent is not None else -1 for b in bones]
    rest = np.array([np.array(b.matrix_local) for b in bones], np.float64).reshape(-1, 4, 4)
    return names, R.Rig(parents, rest, np.array(obj.matrix_world, np.float64))


def _basis_now(obj, names) -> np.ndarray:
    """(B, 4, 4) each bone's pose basis as it is."""
    pbs = obj.pose.bones
    return np.array([np.array(pbs[n].matrix_basis) for n in names], np.float64).reshape(-1, 4, 4)


def clip_action(src):
    """(action, its F-curves) that play on the clip's armature, or (None, None)."""
    ad = src.animation_data
    act = ad.action if ad is not None else None
    fcurves = rig.slot_fcurves(act, getattr(ad, "action_slot", None)) if act is not None else None
    return (act, fcurves) if fcurves is not None and len(fcurves) else (None, None)


def clip_frames(src) -> tuple[int, int] | None:
    act, _ = clip_action(src)
    if act is None:
        return None
    start, end = act.frame_range
    return int(round(start)), int(round(end))


def _quat_matrices(q: np.ndarray) -> np.ndarray:
    """(F, 3, 3) from (F, 4) quaternions (w, x, y, z), normalised."""
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def clip_basis(src, names, frames) -> np.ndarray:
    """(F, B, 4, 4) each bone's pose basis on each frame, from the F-curves of the clip's action (a channel without
    one keeps its value)."""
    _, fcurves = clip_action(src)
    by = {(fc.data_path, fc.array_index): fc for fc in fcurves or ()}
    frames = [float(f) for f in frames]
    out = np.tile(np.eye(4), (len(frames), len(names), 1, 1))

    def channel(base, prop, now):
        cols = []
        for i, value in enumerate(now):
            fc = by.get((f"{base}.{prop}", i))
            cols.append([fc.evaluate(f) for f in frames] if fc is not None else [value] * len(frames))
        return np.array(cols, np.float64).T

    for b, name in enumerate(names):
        pb = src.pose.bones[name]
        base = f'pose.bones["{bpy.utils.escape_identifier(name)}"]'
        mode = pb.rotation_mode
        if mode == "QUATERNION":
            rot = _quat_matrices(channel(base, "rotation_quaternion", pb.rotation_quaternion))
        elif mode == "AXIS_ANGLE":
            aa = channel(base, "rotation_axis_angle", pb.rotation_axis_angle)
            half = aa[:, 0] / 2.0
            axis = aa[:, 1:] / np.maximum(np.linalg.norm(aa[:, 1:], axis=1, keepdims=True), 1e-30)
            rot = _quat_matrices(np.concatenate([np.cos(half)[:, None], axis * np.sin(half)[:, None]], axis=1))
        else:
            rot = euler_to_matrix(channel(base, "rotation_euler", pb.rotation_euler), mode, degrees=False)
        scale = channel(base, "scale", pb.scale)
        out[:, b, :3, :3] = rot * scale[:, None, :]
        out[:, b, :3, 3] = channel(base, "location", pb.location)
    return out


def _check(context, arm, src) -> None:
    """Raise _Refused when the retarget can't run now."""
    if arm is None:
        raise _Refused("Pick the character as Target: an armature assembled with a body")
    if src is None:
        raise _Refused("Pick the clip's armature as Source: import the clip first (File > Import > Motion Capture "
                       "(.bvh) or FBX (.fbx))")
    if not _is_clip(src):
        raise _Refused(f"{src.name} is a character: pick the clip's armature as Source")
    if context.scene.objects.get(src.name) != src:
        raise _Refused(f"{src.name} isn't in this scene: pick the clip's armature again")
    if rig.baked(arm):
        raise _Refused(rig.baked_message(arm))
    why = keying.problem(arm)
    if why:
        raise _Refused(why)
    for o in context.scene.objects:
        if o.type == "ARMATURE" and o.get(rig.PROP_EDITING):
            raise _Refused(f"Finish editing the pose of {o.name} in the Pose Editor first")
    for o in (arm, src):
        if o.mode == "EDIT":
            raise _Refused(f"{o.name} is in Edit Mode: go back to Object or Pose Mode first")
    if not len(_st(context).bones):
        raise _Refused("The bone map is empty: pick a Bone Map preset, or load one")


def _plan(context, arm, src):
    """(plan, clip bone names, clip Rig, body bone names, body Rig, notes) for the map and options as they are."""
    st = _st(context)
    t_names, tgt = _skeleton(arm)
    s_names, clip = _skeleton(src)
    t_index, s_index = {n: i for i, n in enumerate(t_names)}, {n: i for i, n in enumerate(s_names)}
    joints = body_joints(arm)
    if not st.fingers:
        joints = [j for j in joints if not R.is_digit(j)]
    keyable = [t_index[j] for j in joints]
    mapping, missing = _mapping(st, src)
    pairs = {t_index[j]: s_index[b] for j, b in mapping.items() if j in t_index and t_index[j] in keyable}
    try:
        plan = R.plan(clip, tgt, t_names, _basis_now(arm, t_names), pairs, keyable)
    except ValueError as exc:
        raise _Refused(f"{exc} (Bone Map)") from exc
    notes = list(plan.notes)
    if missing:
        notes.append(f"{src.name} has no bone of the map for {_some(missing)}: those joints keep their pose")
    return plan, s_names, clip, t_names, tgt, notes


# --------------------------------------------------------------------------- keys


def _channels(arm):
    """The character's action (one is made if it has none) and a function giving the F-curve of a channel of it.
    Raises _Refused when the action plays on something else too."""
    ad = arm.animation_data or arm.animation_data_create()
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(f"{arm.name}Action")
        ad.action = act
    slot = getattr(ad, "action_slot", None)
    if rig._plays_elsewhere(arm, act, slot):
        raise _Refused(f"{arm.name}'s action {act.name} also plays elsewhere (another object, or an NLA strip): give "
                       f"{arm.name} an action of its own first")
    if hasattr(act, "fcurve_ensure_for_datablock"):            # Blender 4.4 and later: slotted actions
        def get(path, index, group):
            return act.fcurve_ensure_for_datablock(arm, path, index=index, group_name=group)
    else:
        def get(path, index, group):
            return act.fcurves.find(path, index=index) or act.fcurves.new(path, index=index, action_group=group)
    return act, get


def _put(fc, frames: np.ndarray, values: np.ndarray) -> None:
    """Key the values on the frames, linear in between; the channel's keys on those frames go, the others stay."""
    global _LINEAR
    if _LINEAR is None:
        _LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    pts = fc.keyframe_points
    if len(pts):
        co = np.empty(2 * len(pts), np.float64)
        pts.foreach_get("co", co)
        inside = np.flatnonzero((co[0::2] > frames[0] - 0.5) & (co[0::2] < frames[-1] + 0.5))
        if len(inside) == len(pts) and hasattr(pts, "clear"):
            pts.clear()
        else:
            for i in inside[::-1]:
                pts.remove(pts[int(i)], fast=True)
    keep, n = len(pts), len(frames)
    pts.add(n)
    co = np.empty(2 * (keep + n), np.float64)
    pts.foreach_get("co", co)
    co[2 * keep::2], co[2 * keep + 1::2] = frames, values
    pts.foreach_set("co", co)
    interp = np.empty(keep + n, np.int32)
    pts.foreach_get("interpolation", interp)
    interp[keep:] = _LINEAR
    pts.foreach_set("interpolation", interp)
    fc.update()


def _rotations(pb, mats: np.ndarray) -> tuple[str, np.ndarray]:
    """(property, (F, n) values) of the bone's rotation in its rotation mode, each frame continuing the one before."""
    mode, out, prev = pb.rotation_mode, [], None
    for m in mats:
        r = Matrix(m[:3, :3].tolist())
        if mode == "QUATERNION":
            q = r.to_quaternion()
            if prev is not None and q.dot(prev) < 0:
                q.negate()
            prev = q
            out.append(tuple(q))
        elif mode == "AXIS_ANGLE":
            axis, angle = r.to_quaternion().to_axis_angle()
            out.append((angle, *axis))
        else:
            e = r.to_euler(mode, prev) if prev is not None else r.to_euler(mode)
            prev = e
            out.append(tuple(e))
    prop = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
    return prop, np.array(out, np.float64)


def write_keys(arm, names, frames, basis: np.ndarray, hips: str) -> int:
    """Key each bone of `names` on `frames` from its pose basis (F, K, 4, 4): its rotation, and the hips' location.
    Returns how many F-curves got keys."""
    _, get = _channels(arm)
    frames = np.asarray(frames, np.float64)
    count = 0
    for k, name in enumerate(names):
        pb = arm.pose.bones[name]
        base = f'pose.bones["{bpy.utils.escape_identifier(name)}"]'
        prop, values = _rotations(pb, basis[:, k])
        channels = [(prop, values)] + ([("location", basis[:, k, :3, 3])] if name == hips else [])
        for prop, values in channels:
            for i in range(values.shape[1]):
                _put(get(f"{base}.{prop}", i, name), frames, values[:, i])
                count += 1
    return count


# --------------------------------------------------------------------------- operators


def retarget(op, context) -> set:
    st = _st(context)
    arm, src = target_rig(context), st.source
    _check(context, arm, src)
    span = clip_frames(src)
    if span is None:
        raise _Refused(f"{src.name} has no animation: import the clip with its animation, or give it an action")
    frames = np.arange(span[0], span[1] + 1)
    wm = context.window_manager
    wm.progress_begin(0, 3)
    try:
        plan, s_names, clip, t_names, tgt, notes = _plan(context, arm, src)
        wm.progress_update(1)
        basis = R.solve(plan, clip, tgt, clip_basis(src, s_names, frames), scale_root=st.scale_root, feet=st.feet)
        wm.progress_update(2)
        keyed = [t_names[b] for b in plan.keyed]
        hips = t_names[plan.pairs[plan.hips][0]]
        with rig.handlers_paused():
            write_keys(arm, keyed, frames, basis, hips)
    finally:
        wm.progress_end()
    context.scene.frame_set(context.scene.frame_current)
    st.status = (f"Retargeted {src.name} onto {arm.name}: frames {span[0]}-{span[1]}, {len(keyed)} joints keyed "
                 f"({len(plan.pairs)} mapped), legs x{plan.k:.2f}")
    op.report({"INFO"}, st.status)
    scene = context.scene
    if span[0] < scene.frame_start or span[1] > scene.frame_end:
        notes.append(f"The scene plays frames {scene.frame_start}-{scene.frame_end}: set its Start and End to "
                     f"{span[0]}-{span[1]} to see the whole clip")
    for text in notes:
        op.report({"WARNING"}, text)
    return {"FINISHED"}


def match_rest(op, context) -> set:
    st = _st(context)
    arm, src = target_rig(context), st.source
    _check(context, arm, src)
    plan, _, _, t_names, tgt, notes = _plan(context, arm, src)
    pbs = arm.pose.bones
    for b, m in zip(plan.keyed, R.matched_basis(tgt, plan)):
        pbs[t_names[b]].matrix_basis = Matrix(m.tolist())
    context.view_layer.update()
    st.status = (f"{arm.name} is in the rest pose of {src.name} ({len(plan.keyed)} joints, not keyed): its limbs "
                 f"should point the way the clip's do at rest")
    op.report({"INFO"}, st.status)
    for text in notes:
        op.report({"WARNING"}, text)
    return {"FINISHED"}


class MFB_OT_retarget(bpy.types.Operator):
    """Key the clip's motion on the character's body joints, on the clip's frames. The twist and corrective joints
    follow through the body rig"""
    bl_idname = "mfb.retarget"
    bl_label = "Retarget"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return target_rig(context) is not None and _st(context).source is not None

    def execute(self, context):
        try:
            return retarget(self, context)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MFB_OT_retarget_match_rest(bpy.types.Operator):
    """Pose the character in the clip's rest pose, joint by joint, to check the bone map before you retarget
    (not keyed)"""
    bl_idname = "mfb.retarget_match_rest"
    bl_label = "Match Rest Pose"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return target_rig(context) is not None and _st(context).source is not None

    def execute(self, context):
        try:
            return match_rest(self, context)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MFB_OT_retarget_auto_map(bpy.types.Operator):
    """Fill the bone map from the preset again, by the clip's bone names"""
    bl_idname = "mfb.retarget_auto_map"
    bl_label = "Auto-Map"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return target_rig(context) is not None

    def execute(self, context):
        st = _st(context)
        if st.preset == CUSTOM:
            _fill(context)
        else:
            _fill(context, _PRESETS[st.preset][2])
        mapped = sum(1 for row in st.bones if row.bone)
        st.status = f"Mapped {mapped} of {len(st.bones)} joints"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_retarget_save_map(bpy.types.Operator, ExportHelper):
    """Save the bone map as a JSON file, to use again or share"""
    bl_idname = "mfb.retarget_save_map"
    bl_label = "Save Bone Map"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return len(_st(context).bones) > 0

    def execute(self, context):
        st = _st(context)
        data = R.map_data(Path(self.filepath).stem, {row.joint: row.bone for row in st.bones})
        try:
            Path(self.filepath).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            self.report({"ERROR"}, f"Couldn't write {self.filepath}: {exc}")
            return {"CANCELLED"}
        st.status = f"Saved the bone map ({len(data['bones'])} joints) to {Path(self.filepath).name}"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_retarget_load_map(bpy.types.Operator, ImportHelper):
    """Load a bone map from a JSON file (saved with Save Bone Map, or written by hand: {"bones": {"pelvis": "Hips",
    ...}})"""
    bl_idname = "mfb.retarget_load_map"
    bl_label = "Load Bone Map"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        global _busy
        try:
            _, candidates = R.load_map(self.filepath)
        except ValueError as exc:
            self.report({"ERROR"}, f"{Path(self.filepath).name} can't be loaded: {exc}")
            return {"CANCELLED"}
        st = _st(context)
        _busy = True
        try:
            st.preset = CUSTOM
        finally:
            _busy = False
        _fill(context, candidates)
        mapped = sum(1 for row in st.bones if row.bone)
        st.status = f"Loaded {Path(self.filepath).name}: {mapped} of {len(st.bones)} joints mapped"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_UL_retarget_bones(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        src = data.source
        found = bool(item.bone) and src is not None and item.bone in src.data.bones
        row = layout.split(factor=0.42)
        row.label(text=item.joint, icon="BONE_DATA" if found else ("ERROR" if item.bone else "DOT"))
        if src is not None:
            row.prop_search(item, "bone", src.data, "bones", text="")
        else:
            row.prop(item, "bone", text="")

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        src = data.source
        bones = src.data.bones if src is not None else {}
        flags = [self.bitflag_filter_item if not data.unmapped_only or not (i.bone and i.bone in bones) else 0
                 for i in items]
        if self.filter_name:
            pattern = self.filter_name.lower()
            flags = [f if pattern in i.joint.lower() or pattern in i.bone.lower() else 0 for f, i in zip(flags, items)]
        return flags, []


class MFB_PT_retarget(bpy.types.Panel):
    bl_label = "Retarget"
    bl_idname = "MFB_PT_retarget"
    bl_ui_units_x = 18          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, arm = _st(context), target_rig(context)
        layout = self.layout
        col = layout.column(align=True)
        col.prop(st, "source")
        col.prop(st, "target")
        if st.target is None and arm is not None:
            col.label(text=arm.name, icon="OUTLINER_OB_ARMATURE")
        if arm is None:
            layout.label(text="Pick a character assembled with a body")
            return
        if st.source is None:
            layout.label(text="Import a clip (BVH or FBX), then pick its armature")
        else:
            span = clip_frames(st.source)
            layout.label(text=f"Clip frames {span[0]}-{span[1]}" if span else f"{st.source.name} has no animation",
                         icon="ACTION" if span else "ERROR")
        row = layout.row(align=True)
        row.prop(st, "preset", text="")
        row.operator("mfb.retarget_auto_map", text="", icon="FILE_REFRESH")
        row.operator("mfb.retarget_load_map", text="", icon="FILEBROWSER")
        row.operator("mfb.retarget_save_map", text="", icon="FILE_TICK")
        if st.bones:
            mapping, missing = _mapping(st, st.source)
            layout.label(text=f"{len(mapping)} of {len(st.bones)} joints mapped", icon="BONE_DATA")
            layout.template_list("MFB_UL_retarget_bones", "", st, "bones", st, "index", rows=6)
            layout.prop(st, "unmapped_only")
            if st.source is not None:
                used = set(mapping.values())
                spare = [b.name for b in st.source.data.bones if b.name not in used]
                if spare:
                    layout.label(text=f"Clip bones not in the map: {_some(spare, 3)}", icon="INFO")
        col = layout.column(align=True)
        col.prop(st, "fingers")
        col.prop(st, "scale_root")
        col.prop(st, "feet")
        row = layout.row(align=True)
        row.operator("mfb.retarget_match_rest", icon="ARMATURE_DATA")
        row.operator("mfb.retarget", icon="ACTION_TWEAK")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_RetargetBone, MFB_RetargetState, MFB_OT_retarget, MFB_OT_retarget_match_rest, MFB_OT_retarget_auto_map,
           MFB_OT_retarget_save_map, MFB_OT_retarget_load_map, MFB_UL_retarget_bones, MFB_PT_retarget)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_retarget = PointerProperty(type=MFB_RetargetState)


def unregister():
    del bpy.types.Scene.mfb_retarget
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

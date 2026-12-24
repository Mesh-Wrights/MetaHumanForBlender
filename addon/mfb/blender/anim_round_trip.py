"""Animation Round Trip: bring face and body animation from Unreal onto a character, to fix it in Blender and send it
back with Export to Unreal.

Face: a face curves file (<name>_face_curves.json), which ue/mfb_export_face_curves.py writes from an Animation
Sequence, or Export to Unreal writes from Blender. Each CTRL_expressions_<control> curve becomes keys on the face
root's raw attribute of that control, one per frame of the scene (linear in between when the file's frame rate is
another), and the face rig is switched to Raw Attributes, which drives the face from them, as Unreal's RigLogic does.

Body: an FBX of the Animation Sequence as Unreal exports it. It is imported on the side; core.anim_import fits the
file's skeleton onto the rig's by the joints' rest positions (units and axes), and each bone of the rig with a bone
of the same name in the file is keyed with that bone's turn from its rest, frame by frame (location and quaternion,
linear). Joints the rigs drive (the body's twist and corrective joints, the face's joints) are skipped: the rigs work
them out from the others, in Blender as in Unreal. What the import made is removed again.

In both, the curves keyed are replaced from the Start frame on as a whole: their keys from before are removed. A
face control the file has no curve for loses the keys the import before this one gave it (the rig remembers which
controls that keyed, PROP_TAKE): the take is the whole face. Keys made by hand, or by another tool, stay.
"""
from __future__ import annotations

import json
import math
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, IntProperty, StringProperty

from . import keying, rig
from .ctx import set_mode
from .export_ue import _placements, ue_curve_name
from .expression_ui import _body_owner
from ..core import anim_import as A

_LINEAR = None


class Refused(Exception):
    """Nothing was changed."""


# --------------------------------------------------------------------------- keys


def _fcurves(arm):
    """The F-curves of the armature's own action (made, with its slot, when it has none)."""
    ad = arm.animation_data or arm.animation_data_create()
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(f"{arm.name}Action")
        ad.action = act
    if not hasattr(act, "slots"):
        return act.fcurves
    slot = ad.action_slot
    if slot is None:
        slot = act.slots.new(id_type="OBJECT", name=arm.name)
        ad.action_slot = slot
    layer = act.layers[0] if len(act.layers) else act.layers.new("Layer")
    strip = layer.strips[0] if len(layer.strips) else layer.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True).fcurves


def _key(fcurves, path: str, index: int, frames, values, group: str) -> None:
    """Replace a channel's keys by these, linear in between."""
    global _LINEAR
    if _LINEAR is None:
        _LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    fc = fcurves.find(path, index=index)
    if fc is not None:
        fcurves.remove(fc)
    fc = None
    for kwargs in ({"group_name": group}, {"action_group": group}, {}):
        try:
            fc = fcurves.new(path, index=index, **kwargs)
            break
        except TypeError:
            continue
    n = len(frames)
    pts = fc.keyframe_points
    pts.add(n)
    co = np.empty(2 * n, np.float32)
    co[0::2], co[1::2] = frames, values
    pts.foreach_set("co", co)
    pts.foreach_set("interpolation", [_LINEAR] * n)
    fc.update()


# --------------------------------------------------------------------------- face


def face_plan(arm, path: str) -> dict:
    """Read and check a face curves file for a character, before anything changes."""
    if not arm.get("mfb_head_dna"):
        raise Refused(f"{arm.name} has no head DNA: face curves have nothing to drive")
    root = arm.pose.bones.get(rig.FACE_ROOT)
    if root is None:
        raise Refused(f"{arm.name} has no {rig.FACE_ROOT} bone to hold the face curves")
    try:
        fps_file, times, curves = A.load_face_curves(path)
    except (OSError, ValueError) as exc:
        raise Refused(f"{os.path.basename(path)}: {exc}") from None
    rt = rig.runtime(arm, "head")
    attrs = {ue_curve_name(n): rig.raw_attr_name(n) for n in rt.dna.definition.raw_control_names}
    known = {c: v for c, v in curves.items() if c in attrs}
    if not known:
        raise Refused(f"{os.path.basename(path)} has no curve of {arm.name}'s face (CTRL_expressions_...)")
    return {"fps": fps_file, "times": times, "known": known, "attrs": attrs, "unknown": sorted(set(curves) - set(known))}


# On the rig: the raw attributes of the face root the last Import Animation keyed (a JSON list of their names), so
# that the next one can take away what it doesn't key itself.
PROP_TAKE = "mfb_face_take"


def _last_take(arm) -> set[str]:
    """The face root's raw attributes the import before keyed on this rig (PROP_TAKE); none if it doesn't say."""
    try:
        names = json.loads(arm.get(PROP_TAKE) or "[]")
    except (TypeError, ValueError):
        return set()
    return {n for n in names if isinstance(n, str)} if isinstance(names, list) else set()


def import_face(context, arm, plan: dict, start: int) -> dict:
    """Key the face root's raw attributes from a face_plan, from frame `start`. Returns what to report."""
    root = arm.pose.bones[rig.FACE_ROOT]
    times, known, attrs = plan["times"], plan["known"], plan["attrs"]
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    fcurves = _fcurves(arm)
    count = 0
    for name, values in known.items():
        samples = A.on_frames(times, values, fps)
        count = len(samples)
        attr = attrs[name]
        if attr not in root:
            root[attr] = 0.0
        _key(fcurves, f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]', 0, start + np.arange(len(samples)), samples,
             rig.FACE_ROOT)
    # The take is the whole face: a control it has no curve for is at neutral in it (the Unreal script writes only
    # the curves the Animation Sequence has). The keys the take before this one gave such a control would play under
    # this one, so they go, and face_to_take puts the control at neutral. Only what an import keyed, which the rig
    # remembers: a control keyed by hand, or by another tool, is the user's and still plays.
    taken = {attrs[name] for name in known}
    dropped = 0
    for attr in sorted(_last_take(arm) - taken):
        fc = fcurves.find(f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]', index=0)
        if fc is not None:
            fcurves.remove(fc)
            dropped += 1
    arm[PROP_TAKE] = json.dumps(sorted(taken))
    rig.face_to_take(arm)
    return {"curves": len(known), "frames": count, "unknown": plan["unknown"], "fps": plan["fps"], "scene_fps": fps,
            "dropped": dropped}


# --------------------------------------------------------------------------- body


def _hierarchy(arm) -> list:
    """The rig's bones, each after its parent."""
    out, todo = [], [b for b in arm.data.bones if b.parent is None]
    while todo:
        b = todo.pop(0)
        out.append(b)
        todo = list(b.children) + todo
    return out


def _driven(arm) -> set[str]:
    """Joints the character's rigs write, at any LOD: never keyed. The rig may run at a lower one now (Face Rig LOD,
    the game LOD preview), where it leaves joints alone that it writes at LOD 0."""
    out = set()
    for kind, on in (("body", arm.get(rig.PROP_BODY_RIG) and arm.get(rig.PROP_BODY_DNA)),
                     ("head", arm.get("mfb_head_dna"))):
        if on:
            rt = rig.runtime(arm, kind)
            names = rt.dna.definition.joint_names
            out |= {names[j] for j in np.nonzero(rt.rig.driven_joints())[0]}
            out |= {names[j] for g in rt.dna.behavior.joint_groups for j in np.unique(g.output_indices // 9)}
    return out


def _import_fbx(path: str) -> tuple[bpy.types.Object, list, float]:
    """Import the FBX on the side. Returns its armature (the one with most bones), what the import made and the
    file's frame rate. Blender's importer sets the scene's rate to the file's, goes to Object Mode and selects what it
    made: all are put back, as the rest of the scene is animated at its own rate."""
    render, layer = bpy.context.scene.render, bpy.context.view_layer
    rate, active = (render.fps, render.fps_base), layer.objects.active
    mode = active.mode if active is not None else "OBJECT"
    selected = [o for o in layer.objects if o.select_get()]
    try:
        return _import_file(path, render)
    finally:
        render.fps, render.fps_base = rate
        for o in layer.objects:
            o.select_set(o in selected)
        layer.objects.active = active
        if active is not None and active.mode != mode:
            set_mode(active, mode)


def _import_file(path: str, render) -> tuple[bpy.types.Object, list, float]:
    before = {kind: set(getattr(bpy.data, kind)) for kind in ("objects", "armatures", "meshes", "actions",
                                                             "materials", "images", "collections")}
    try:                # leaf bones too: on a body without a head's joints, `head` itself is one
        r = bpy.ops.import_scene.fbx(filepath=path, use_anim=True, ignore_leaf_bones=False,
                                     automatic_bone_orientation=False, use_custom_props=False)
    except RuntimeError as exc:
        r, error = {"CANCELLED"}, str(exc)
    else:
        error = ""
    made = [(kind, d) for kind, old in before.items() for d in getattr(bpy.data, kind) if d not in old]
    arms = [d for kind, d in made if kind == "objects" and d.type == "ARMATURE"]
    if "FINISHED" not in r or not arms:
        _remove(made)
        raise Refused(f"{os.path.basename(path)}: {error or 'no armature in the file'}")
    return max(arms, key=lambda o: len(o.data.bones)), made, render.fps / render.fps_base


def _remove(made) -> None:
    for kind in ("objects", "collections", "meshes", "armatures", "materials", "images", "actions"):
        for k, d in made:
            if k == kind:
                try:
                    getattr(bpy.data, kind).remove(d)
                except ReferenceError:
                    pass


def import_body(context, arm, path: str, start: int) -> dict:
    """Key the rig's bones from an FBX animation, from frame `start`, one key per frame of the scene: a file at
    another frame rate is read between its frames, so it lasts as long as in Unreal. Returns what to report."""
    src, made, rate = _import_fbx(path)
    try:
        scene = context.scene
        act = src.animation_data.action if src.animation_data else None
        if act is None:
            raise Refused(f"{os.path.basename(path)} holds no animation")
        first, last = (int(round(f)) for f in act.frame_range)
        names = [b.name for b in arm.data.bones if b.name in src.data.bones]
        if len(names) < 3:
            raise Refused(f"{os.path.basename(path)}'s skeleton shares {len(names)} joint names with {arm.name}: "
                          f"is it this character's animation?")
        sw, aw = np.array(src.matrix_world), np.array(arm.matrix_world)
        src_rest = {n: sw @ np.array(src.data.bones[n].matrix_local) for n in names}
        dst_rest_world = {n: aw @ np.array(arm.data.bones[n].matrix_local) for n in names}
        heads = np.array([src_rest[n][:3, 3] for n in names])
        dst_heads = np.array([dst_rest_world[n][:3, 3] for n in names])
        fit = A.similarity_matrix(*A.similarity(heads, dst_heads))
        off = np.linalg.norm((heads @ fit[:3, :3].T + fit[:3, 3]) - dst_heads, axis=1)
        tall = float(np.ptp(dst_heads, axis=0).max())
        if off.max() > A.REST_MATCH * tall:
            worst = names[int(off.argmax())]
            raise Refused(f"{os.path.basename(path)}'s skeleton isn't {arm.name}'s at rest ({worst} is "
                          f"{100 * off.max() / tall:.0f}% of its height away): export the animation from Unreal "
                          f"with the character's own skeleton, with Export Preview Mesh on")
        skip = _driven(arm)
        order = _hierarchy(arm)
        rest = {b.name: np.array(b.matrix_local) for b in order}
        keyed = [b.name for b in order if b.name in src_rest and b.name not in skip]
        to_arm = np.linalg.inv(aw)
        fps = scene.render.fps / scene.render.fps_base
        step = rate / fps                                       # frames of the file per frame of the scene
        frames = [min(first + i * step, last) for i in range(int(round((last - first) / step)) + 1)]
        loc = {n: np.empty((len(frames), 3)) for n in keyed}
        rot = {n: np.empty((len(frames), 4)) for n in keyed}
        keep = scene.frame_current
        with rig.handlers_paused():
            for i, f in enumerate(frames):
                scene.frame_set(int(math.floor(f)), subframe=f - math.floor(f))
                pose = {}
                for b in order:
                    n = b.name
                    if n in src_rest:
                        world = A.carry(src_rest[n], sw @ np.array(src.pose.bones[n].matrix), dst_rest_world[n], fit)
                        pose[n] = to_arm @ world
                    elif b.parent is not None:      # follows its parent, at rest under it
                        pose[n] = pose[b.parent.name] @ np.linalg.inv(rest[b.parent.name]) @ rest[n]
                    else:
                        pose[n] = rest[n]
                    if n in loc:
                        p = b.parent.name if b.parent is not None else None
                        m = A.basis(rest[n], pose[n], rest.get(p), pose.get(p)) if p else A.basis(rest[n], pose[n])
                        loc[n][i] = m[:3, 3]
                        rot[n][i] = A.quat(m)
            scene.frame_set(keep)
    finally:
        _remove(made)
    fcurves = _fcurves(arm)
    at = start + np.arange(len(frames))
    for n in keyed:
        pb = arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        q = A.continuous(rot[n])
        for k in range(3):
            _key(fcurves, f'pose.bones["{n}"].location', k, at, loc[n][:, k], n)
        for k in range(4):
            _key(fcurves, f'pose.bones["{n}"].rotation_quaternion', k, at, q[:, k], n)
    roots = [b.name for b in order if b.parent is None and b.name in loc]
    walks = any(np.ptp(loc[n], axis=0).max() > 1e-3 * tall for n in roots)
    twice = walks and len(_placements(arm, start, start + len(frames) - 1)) > 1
    scene.frame_set(keep)                           # _placements leaves another one
    return {"bones": len(keyed), "frames": len(frames), "fps": rate, "scene_fps": fps, "twice": twice,
            "skipped": len([n for n in names if n in skip])}


# --------------------------------------------------------------------------- operator


def _rigs(arm) -> tuple:
    """(the armature the face curves go on, the one the body's animation goes on) of a character: the same one, or
    with separate skeletons the head's and the body's it follows, whichever of the two is given."""
    body = _body_owner(arm) or arm
    if arm.get("mfb_head_dna"):
        return arm, body
    head = next((o for o in bpy.data.objects if o.type == "ARMATURE" and o != arm and o.get("mfb_head_dna")
                 and _body_owner(o) == arm), arm)
    return head, body


class MFB_OT_import_animation(bpy.types.Operator):
    """Bring face curves and body animation from Unreal onto a character, to fix them here and send them back with
    Export to Unreal"""
    bl_idname = "mfb.import_animation"
    bl_label = "Import Animation"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature")
    face_path: StringProperty(name="Face Curves", subtype="FILE_PATH",
                              description="A face curves file (.json), as mfb_export_face_curves.py writes it in "
                                          "Unreal. Empty: no face animation")
    body_path: StringProperty(name="Body FBX", subtype="FILE_PATH",
                              description="The Animation Sequence exported from Unreal as FBX. Empty: no body "
                                          "animation")
    start: IntProperty(name="Start Frame", default=1, description="The frame the animation starts on")
    fit_range: BoolProperty(name="Set Frame Range", default=True,
                            description="Set the scene's frame range to the imported animation")

    def invoke(self, context, event):
        from .unreal_check import picked
        from .export_ue import first_rig
        arm = picked(context) or first_rig(context.scene)
        if not self.armature and arm is not None:
            self.armature = arm.name
        self.start = context.scene.frame_start
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "face_path")
        layout.prop(self, "body_path")
        layout.prop(self, "start")
        layout.prop(self, "fit_range")

    def execute(self, context):
        arm = context.scene.objects.get(self.armature)
        if arm is None or arm.type != "ARMATURE" or not (arm.get("mfb_head_dna") or arm.get(rig.PROP_BODY_DNA)):
            self.report({"ERROR"}, "Pick an assembled character's rig")
            return {"CANCELLED"}
        head_arm, body_arm = _rigs(arm)
        rigs = ([head_arm] if self.face_path else []) + ([body_arm] if self.body_path else [])
        for a in rigs or [arm]:
            if rig.baked(a):
                self.report({"ERROR"}, rig.baked_message(a))
                return {"CANCELLED"}
        face, body = bpy.path.abspath(self.face_path), bpy.path.abspath(self.body_path)
        if not self.face_path and not self.body_path:
            self.report({"ERROR"}, "Choose a face curves file, a body FBX, or both")
            return {"CANCELLED"}
        for p in [x for x in (face if self.face_path else "", body if self.body_path else "") if x]:
            if not os.path.isfile(p):
                self.report({"ERROR"}, f"{p} doesn't exist")
                return {"CANCELLED"}
        why = (keying.controls_problem(body_arm) if self.body_path else "") or next(
            filter(None, map(keying.action_problem, rigs)), "")
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        lines, frames, twice = [], 0, ""
        try:
            plan = face_plan(head_arm, face) if self.face_path else None    # checked before anything is keyed
            if self.body_path:      # first: the FBX import may refuse, and then nothing is keyed
                b = import_body(context, body_arm, body, self.start)
                frames = max(frames, b["frames"])
                lines.append(f"{b['bones']} bones over {b['frames']} frames"
                             + (f" ({b['fps']:g} fps in the file, {b['scene_fps']:g} in the scene)"
                                if abs(b["fps"] - b["scene_fps"]) > 1e-3 else "")
                             + (f" ({b['skipped']} the rigs drive left out)" if b["skipped"] else ""))
                if b["twice"]:
                    twice = (f". {body_arm.name} also moves in Object Mode, and both movements add up: clear the "
                             f"object's own keys if the file holds them already")
            if self.face_path:
                f = import_face(context, head_arm, plan, self.start)
                frames = max(frames, f["frames"])
                lines.append(f"{f['curves']} face curves over {f['frames']} frames, Raw Attributes"
                             + (f" ({len(f['unknown'])} curves not of this face left out)" if f["unknown"] else "")
                             + (f" (the keys of the import before removed from {f['dropped']} face controls the "
                                f"file doesn't have)" if f["dropped"] else ""))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if self.fit_range and frames:
            context.scene.frame_start, context.scene.frame_end = self.start, self.start + frames - 1
        context.scene.frame_set(self.start)
        for a in dict.fromkeys((body_arm, head_arm)):       # the body first: the head's joints follow it
            rig.update_rig(a, force=True)
            context.view_layer.update()
        self.report({"WARNING"} if twice else {"INFO"},
                    f"{' and '.join(dict.fromkeys(a.name for a in rigs))}: " + "; ".join(lines) + twice)
        return {"FINISHED"}


class MFB_OT_save_unreal_scripts(bpy.types.Operator):
    """Save the Unreal Editor scripts for the round trip: mfb_export_face_curves.py writes an Animation Sequence's
    face curves for Import Animation; mfb_import_face_curves.py adds them back to a sequence"""
    bl_idname = "mfb.save_unreal_scripts"
    bl_label = "Save Unreal Scripts"
    directory: StringProperty(subtype="DIR_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        import shutil
        folder = bpy.path.abspath(self.directory)
        if not os.path.isdir(folder):
            self.report({"ERROR"}, f"{folder} isn't a folder")
            return {"CANCELLED"}
        ue = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ue")
        names = ("mfb_export_face_curves.py", "mfb_import_face_curves.py")
        try:
            for n in names:
                shutil.copy(os.path.join(ue, n), os.path.join(folder, n))
        except OSError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {', '.join(names)} to {folder}")
        return {"FINISHED"}


CLASSES = (MFB_OT_import_animation, MFB_OT_save_unreal_scripts)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

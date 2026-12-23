"""Lip Sync Import: key the mouth shapes of a lip sync file (Rhubarb Lip Sync, Papagayo-NG, any Moho switch file) on
a character's face.

core/lipsync.py reads the file and blends the mouth shapes (face board poses from the mouth shapes table) frame by
frame. Here they are keyed the way the face is keyed today (Key Face): on the face board's knobs when the board drives
the face, on the face root's raw attributes (through RigLogic's GUI to raw mapping) in Raw Attributes mode. Only the
controls the mouth shapes move are keyed, so the brows, eyes and the rest keep their own animation; keys of those
controls within the take's frames are replaced, the ones outside stay.

Edit Shapes: Show Shape puts a mouth shape on the board, Store Shape saves the board's mouth as that shape in the
mouth shapes file, Save Shapes File writes the table (the built-in one at first) to a JSON file to edit and use.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from ..core import lipsync as LS
from . import faceboard, keying
from . import meshio as MIO
from . import rig

_ENUMS: dict = {}


def _enum(prop: str, item: str) -> int:
    key = (prop, item)
    if key not in _ENUMS:
        _ENUMS[key] = bpy.types.Keyframe.bl_rna.properties[prop].enum_items[item].value
    return _ENUMS[key]


# --------------------------------------------------------------------------- the character and its table


def character(context, name: str = ""):
    """The character to work on: the named one, else the active object's (a rig or its face board), else the only
    character with a face rig in the scene."""
    if name:
        return bpy.data.objects.get(name)
    obj = context.active_object
    if obj is not None and obj.type == "ARMATURE":
        if obj.get(rig.PROP_RIG):
            return obj
        for arm in context.scene.objects:
            if arm.type == "ARMATURE" and arm.get(rig.PROP_RIG) and arm.get(rig.PROP_BOARD_NAME) == obj.name:
                return arm
    rigs = [o for o in context.scene.objects if o.type == "ARMATURE" and o.get(rig.PROP_RIG) and o.get("mfb_head_dna")]
    return rigs[0] if len(rigs) == 1 else None


def board_of(arm):
    return bpy.data.objects.get(arm.get(rig.PROP_BOARD_NAME, "")) if arm is not None else None


def on_board(arm) -> bool:
    return arm.get(rig.PROP_DRIVE, "BOARD") != "RAW"


def problem(arm) -> str:
    """Why mouth shapes can't go on this character, or ""."""
    if arm is None or arm.type != "ARMATURE" or not arm.get(rig.PROP_RIG):
        return "Choose a character: select its rig or face board (none is selected, and the scene has more than one)"
    if not arm.get("mfb_head_dna"):
        return f"{arm.name} has no face rig: use the head rig's row in the Face Rig panel"
    if rig.baked(arm):
        return rig.baked_message(arm)
    if arm.get(rig.PROP_EDITING) == "head":
        return f"{arm.name}: finish editing the pose in the Pose Editor first"
    if on_board(arm):
        board = board_of(arm)
        if board is None:
            return f"{arm.name} has no face board: set the face to Raw Attributes, or assemble it again"
        owners = [board]
    else:
        if arm.pose.bones.get(rig.FACE_ROOT) is None:
            return f"{arm.name} has no {rig.FACE_ROOT} bone to hold the face's raw attributes"
        owners = [arm]
    for owner in owners:
        for idb in (owner, owner.data):
            if idb.library is not None or idb.override_library is not None:
                return f"{owner.name} comes from a linked file: keys can't go on it here"
        ad = owner.animation_data
        if ad is not None and ad.action is not None and ad.action.library is not None:
            return f"{owner.name} plays an action from a linked file ({ad.action.name}): give it an action of its own"
    return ""


def shapes_path(context) -> str:
    s = getattr(context.scene, "mfb_lip_sync", None)
    return bpy.path.abspath(s.shapes_file) if s is not None and s.shapes_file else ""


def table(context) -> LS.Table:
    """The scene's mouth shapes table: its Shapes File, or the built-in one."""
    return LS.load_table(shapes_path(context) or None)


_shape_items: dict = {"key": None, "items": []}


def _shape_enum(self, context):
    """The table's shapes, for the panel's list (kept so Blender's enum keeps its strings)."""
    path = shapes_path(context) if context is not None else ""
    try:
        stamp = Path(path).stat().st_mtime if path else 0.0
    except OSError:
        stamp = -1.0
    key = (path, stamp)
    if _shape_items["key"] != key:
        try:
            t = LS.load_table(path or None)
            items = [(n, n, t.labels.get(n, "")) for n in t.shapes]
        except LS.LipSyncError as exc:
            items = [("NONE", "(the Shapes File can't be read)", str(exc))]
        _shape_items.update(key=key, items=items)
    return _shape_items["items"]


class MFB_LipSyncSettings(bpy.types.PropertyGroup):
    shapes_file: StringProperty(name="Shapes File", subtype="FILE_PATH",
                                description="The mouth shapes table (JSON) Lip Sync Import and Edit Shapes use. Empty: "
                                            "the built-in one (Save Shapes File writes it, to edit)")
    shape: EnumProperty(name="Mouth Shape", items=_shape_enum, description="The mouth shape to show or store")


# --------------------------------------------------------------------------- keys


def _fcurve(id_owner, owner, path_in_owner: str, index: int, group: str, frame: int):
    """The F-curve of `owner`'s property (on `id_owner`, whose action holds it), made with a key at `frame` the way
    Blender keys it (the action and its slot too, when there is none yet)."""
    owner.keyframe_insert(path_in_owner, index=index, frame=frame, group=group)
    ad = id_owner.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None))
    path = owner.path_from_id(path_in_owner) if not path_in_owner.startswith("[") \
        else owner.path_from_id() + path_in_owner
    fc = fcurves.find(path, index=max(index, 0)) if fcurves is not None else None
    if fc is None:
        raise RuntimeError(f"no F-curve for {path}")
    return fc


def put_keys(fc, frames: np.ndarray, values: np.ndarray) -> int:
    """Key the curve: its keys from the first frame to the last are replaced by the samples that shape it (where it
    bends, core.key_points), with auto clamped handles, so a change eases in and out and never overshoots."""
    pts = fc.keyframe_points
    first, last = float(frames[0]) - 0.5, float(frames[-1]) + 0.5
    for i in range(len(pts) - 1, -1, -1):
        if first <= pts[i].co[0] <= last:
            pts.remove(pts[i], fast=True)
    keep = LS.key_points(values)
    n, start = len(keep), len(pts)
    pts.add(n)
    co = MIO.read(pts, "co", 2)
    co[start:, 0], co[start:, 1] = np.asarray(frames, np.float64)[keep], np.asarray(values, np.float64)[keep]
    MIO.write(pts, "co", co)
    for prop, item in (("interpolation", "BEZIER"), ("handle_left_type", "AUTO_CLAMPED"),
                       ("handle_right_type", "AUTO_CLAMPED")):
        vals = MIO.read(pts, prop, dtype=np.int32)
        vals[start:] = _enum(prop, item)
        MIO.write(pts, prop, vals, np.int32)
    fc.update()
    return n


def board_channels(board, rt, controls: list[str]) -> tuple[list, list[str]]:
    """(pose bone, axis, Blender distance per control unit, column) for each control on the board, and the controls
    the board has no knob for."""
    gui_index = {n: i for i, n in enumerate(rt.dna.definition.gui_control_names)}
    flat = np.asarray(board[faceboard.PROP_GUI_MAP], np.int64).reshape(-1, 2)
    units = faceboard._units(board, len(flat))
    pbs = board.pose.bones
    out, missing = [], []
    for col, name in enumerate(controls):
        gi = gui_index.get(name, -1)
        if gi < 0 or gi >= len(flat) or flat[gi, 0] < 0:
            missing.append(name)
            continue
        out.append((pbs[int(flat[gi, 0])], int(flat[gi, 1]), float(units[gi]), col))
    return out, missing


def mouth_raw(rt, controls: list[str]) -> list[int]:
    """The raw controls the GUI controls move: each at its lowest and highest, through RigLogic's GUI to raw table."""
    rl = rt.rig
    names = rt.dna.definition.gui_control_names
    zero = np.zeros(rl.gui_count, np.float32)
    base = rl.raw_from_gui(zero)
    moved = np.zeros(rl.raw_count, bool)
    for c in controls:
        if c not in names:
            continue
        gi = names.index(c)
        for v in (rl.gui_min[gi], rl.gui_max[gi]):
            g = zero.copy()
            g[gi] = v
            moved |= np.abs(rl.raw_from_gui(g) - base) > 1e-6
    return [int(i) for i in np.nonzero(moved)[0]]


def key_on_board(board, chans, frames: np.ndarray, values: np.ndarray) -> int:
    first = int(frames[0])
    for pb, axis, unit, col in chans:
        pb.location[axis] = float(values[0, col]) * unit
        put_keys(_fcurve(board, pb, "location", axis, pb.name, first), frames, values[:, col] * unit)
    return len(chans)


def key_raw(arm, rt, frames: np.ndarray, gui_cols: list[int], values: np.ndarray, raw_idx: list[int]) -> int:
    """Key the raw attributes `raw_idx` from the GUI values (columns of `values` for `gui_cols`), per frame."""
    rl = rt.rig
    gui = np.zeros((len(frames), rl.gui_count), np.float32)
    gui[:, gui_cols] = values
    raw = np.stack([rl.raw_from_gui(g) for g in gui])
    root = arm.pose.bones[rig.FACE_ROOT]
    first = int(frames[0])
    for i in raw_idx:
        attr = rt.raw_attrs[i]
        root[attr] = float(raw[0, i])
        put_keys(_fcurve(arm, root, f'["{attr}"]', -1, rig.FACE_ROOT, first), frames, raw[:, i])
    return len(raw_idx)


def add_sound(scene, path: Path, frame: int, name: str):
    """The recording as a sound strip at `frame` (one of this name already there is replaced)."""
    se = scene.sequence_editor or scene.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences      # Blender 5 calls them strips
    old = strips.get(name)
    channel = old.channel if old is not None else 1
    if old is not None:
        strips.remove(old)
    else:
        used = {s.channel for s in strips}
        while channel in used:
            channel += 1
    strip = strips.new_sound(name, str(path), channel, frame)
    strip.name = name
    return strip


# --------------------------------------------------------------------------- operators


def _runtime(op, arm):
    """The character's face rig, or None, reported, when it doesn't run (its head DNA missing or unreadable)."""
    try:
        return rig.runtime(arm, "head")
    except Exception as exc:
        op.report({"ERROR"}, f"{arm.name}'s face rig doesn't run: {exc}")
        return None


SETS = ((LS.AUTO, "Auto", "Rhubarb's letters for Rhubarb's TSV, JSON and XML; for a switch file, the set that has "
                          "every name in it"),
        ("Rhubarb", "Rhubarb", "Rhubarb Lip Sync's mouth shapes A to H and X"),
        ("Preston Blair", "Preston Blair", "AI, E, O, U, etc, L, WQ, MBP, FV, rest (Papagayo's default, Rhubarb's "
                                           "--datUsePrestonBlair)"),
        ("Fleming-Dobbs", "Fleming-Dobbs", "Papagayo-NG's Fleming-Dobbs set"),
        ("CMU 39", "CMU 39", "Papagayo-NG's CMU 39 phonemes"))


class MFB_OT_lip_sync_import(bpy.types.Operator):
    """Key the mouth shapes of a lip sync file (Rhubarb Lip Sync's TSV, JSON or XML, or a Moho switch file from
    Rhubarb or Papagayo) on the character's face, blending from shape to shape"""
    bl_idname = "mfb.lip_sync_import"
    bl_label = "Import Lip Sync"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.tsv;*.txt;*.json;*.xml;*.dat", options={"HIDDEN"})
    armature: StringProperty(description="The character's armature (default: the active one)", options={"SKIP_SAVE"})
    start_frame: IntProperty(name="Start Frame", default=1, description="The frame the recording starts on")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=1.5, max=2.0,
                            description="How far the mouth moves: below 1 tones the shapes down")
    smooth: IntProperty(name="Smooth", default=2, min=1, soft_max=6, max=24,
                        description="The frames each mouth shape takes to blend into the next (1: it changes on the "
                                    "frame). A shape shorter than this doesn't open fully")
    shape_set: EnumProperty(name="Shape Names", items=SETS, default=LS.AUTO,
                            description="The tool's set of mouth shape names the file uses")
    dat_fps: FloatProperty(name="Switch File Rate", default=24.0, min=1.0, max=240.0,
                           description="A .dat switch file's frames per second, which the file doesn't say: "
                                       "Rhubarb's --datFrameRate, Papagayo's FPS (24 in both unless changed)")
    sound: BoolProperty(name="Add Sound", default=True,
                        description="Add the recording to the Video Sequencer at the Start Frame, to hear the timing: "
                                    "the sound file the lip sync file names, or one of the same name beside it")
    fit_range: BoolProperty(name="Extend Frame Range", default=True,
                            description="Make the scene's frame range take in every keyed frame")

    def invoke(self, context, event):
        if not self.properties.is_property_set("start_frame"):
            self.start_frame = context.scene.frame_start
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        for prop in ("start_frame", "strength", "smooth", "shape_set", "dat_fps", "sound", "fit_range"):
            layout.prop(self, prop)
        layout.label(text="Mouth shapes: the Shapes File in the Face Rig panel", icon="INFO")

    def execute(self, context):
        arm = character(context, self.armature)
        why = problem(arm) or keying.action_problem(board_of(arm) if on_board(arm) else arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        scene = context.scene
        fps = scene.render.fps / scene.render.fps_base
        path = Path(bpy.path.abspath(self.filepath))
        try:
            track = LS.read_track(path, self.dat_fps)
            tbl = table(context)
            set_name = LS.pick_set(tbl, track.names, track.kind, self.shape_set)
            shapes, unknown = LS.resolve(tbl, set_name, track.cues)
            segs = LS.segments(track.cues, shapes, fps, self.start_frame)
        except LS.LipSyncError as exc:
            self.report({"ERROR"}, f"{path.name}: {exc}")
            return {"CANCELLED"}
        rt = _runtime(self, arm)
        if rt is None:
            return {"CANCELLED"}
        gui_names = rt.dna.definition.gui_control_names
        gui_index = {n: i for i, n in enumerate(gui_names)}
        controls = [c for c in tbl.controls() if c in gui_index]
        foreign = [c for c in tbl.controls() if c not in gui_index]
        if not controls:
            self.report({"ERROR"}, f"None of the mouth shapes' controls is on {arm.name}'s face "
                                   f"({', '.join(foreign[:3])} ...): check the Shapes File")
            return {"CANCELLED"}
        cols = [gui_index[c] for c in controls]
        try:
            frames, values = LS.curves(tbl, segs, controls, self.smooth, self.strength,
                                       rt.rig.gui_min[cols], rt.rig.gui_max[cols])
        except LS.LipSyncError as exc:
            self.report({"ERROR"}, f"{path.name}: {exc}")
            return {"CANCELLED"}

        board = board_of(arm) if on_board(arm) else None
        try:
            with rig.handlers_paused():
                if board is not None:
                    chans, missing = board_channels(board, rt, controls)
                    foreign += missing
                    count = key_on_board(board, chans, frames, values)
                    where = f"face board {board.name}"
                else:
                    rig.drop_seed_keys(arm)
                    count = key_raw(arm, rt, frames, cols, values, mouth_raw(rt, controls))
                    where = "raw attributes"
        except (RuntimeError, TypeError, AttributeError, KeyError) as exc:
            # finished, so that the undo step is there to take back what was keyed
            self.report({"ERROR"}, f"Couldn't key the whole lip sync on {arm.name}: {exc}. Press Ctrl+Z to undo "
                                   f"what was keyed")
            return {"FINISHED"}

        notes = [f"{track.kind}, {set_name} names"]
        if self.sound:
            audio = LS.sound_for(track, path)
            if audio is None:
                notes.append("no sound file found to add")
            else:
                try:
                    add_sound(scene, audio, self.start_frame, f"Lip Sync {path.stem}")
                    notes.append(f"sound {audio.name} added at frame {self.start_frame}")
                except (RuntimeError, TypeError) as exc:
                    notes.append(f"couldn't add the sound {audio.name}: {exc}")
        if self.fit_range:
            scene.frame_start = min(scene.frame_start, int(frames[0]))
            scene.frame_end = max(scene.frame_end, int(frames[-1]))
        if unknown:
            notes.append(f"names the {set_name} set doesn't have, keyed as rest: {', '.join(unknown[:4])}"
                         f"{' ...' if len(unknown) > 4 else ''}")
        if foreign:
            notes.append(f"controls not on this face left out: {', '.join(foreign[:3])}"
                         f"{' ...' if len(foreign) > 3 else ''}")
        scene.frame_set(scene.frame_current)
        rig.update_rig(arm, force=True)
        self.report({"WARNING"} if (unknown or foreign) else {"INFO"},
                    f"Keyed {path.name} on {arm.name}'s {where}: {len(segs)} mouth shapes on {count} channels, "
                    f"frames {int(frames[0])}-{int(frames[-1])} ({'; '.join(notes)})")
        return {"FINISHED"}


def _pose_raw(arm, rt, gui: np.ndarray, raw_idx: list[int]) -> None:
    raw = rt.rig.raw_from_gui(gui)
    root = arm.pose.bones[rig.FACE_ROOT]
    for i in raw_idx:
        root[rt.raw_attrs[i]] = float(raw[i])


class MFB_OT_lip_sync_show_shape(bpy.types.Operator):
    """Put the chosen mouth shape on the character's face (the face board, or the raw attributes in Raw Attributes
    mode): the mouth's controls only, without keys"""
    bl_idname = "mfb.lip_sync_show_shape"
    bl_label = "Show Shape"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(options={"SKIP_SAVE"})
    shape: StringProperty(options={"SKIP_SAVE"}, description="The shape (default: the panel's)")

    def execute(self, context):
        arm = character(context, self.armature)
        why = problem(arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        name = self.shape or context.scene.mfb_lip_sync.shape
        try:
            tbl = table(context)
        except LS.LipSyncError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if name not in tbl.shapes:
            self.report({"ERROR"}, f"The mouth shapes file has no shape {name!r}")
            return {"CANCELLED"}
        rt = _runtime(self, arm)
        if rt is None:
            return {"CANCELLED"}
        names = rt.dna.definition.gui_control_names
        mouth = [i for i, n in enumerate(names) if LS.is_mouth_control(n)]
        board = board_of(arm) if on_board(arm) else None
        gui = faceboard.read_gui(board) if board is not None else np.zeros(rt.rig.gui_count, np.float32)
        gui[mouth] = 0.0
        for c, v in tbl.shapes[name].items():
            if c in names:
                i = names.index(c)
                gui[i] = min(max(v, rt.rig.gui_min[i]), rt.rig.gui_max[i])
        if board is not None:
            faceboard.write_gui(board, gui)
        else:
            _pose_raw(arm, rt, gui, mouth_raw(rt, [names[i] for i in mouth]))
        rig.update_rig(arm, force=True)
        self.report({"INFO"}, f"Showing mouth shape {name} on {arm.name} (not keyed)")
        return {"FINISHED"}


class MFB_OT_lip_sync_store_shape(bpy.types.Operator):
    """Save the face board's mouth (its mouth, jaw, tongue and teeth controls) as the chosen mouth shape in the
    Shapes File"""
    bl_idname = "mfb.lip_sync_store_shape"
    bl_label = "Store Shape"
    bl_options = {"REGISTER"}

    armature: StringProperty(options={"SKIP_SAVE"})
    shape: StringProperty(options={"SKIP_SAVE"}, description="The shape (default: the panel's)")

    def execute(self, context):
        arm = character(context, self.armature)
        why = problem(arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        board = board_of(arm) if on_board(arm) else None
        if board is None:
            self.report({"ERROR"}, f"{arm.name}'s face is in Raw Attributes mode: switch it to Face Board, pose the "
                                   f"mouth on the board, then store it")
            return {"CANCELLED"}
        path = shapes_path(context)
        if not path:
            self.report({"ERROR"}, "Choose a Shapes File to store into: Save Shapes File writes the built-in one "
                                   "to start from")
            return {"CANCELLED"}
        name = self.shape or context.scene.mfb_lip_sync.shape
        try:
            tbl = table(context)
        except LS.LipSyncError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not name:
            self.report({"ERROR"}, "Choose the mouth shape to store")
            return {"CANCELLED"}
        rt = _runtime(self, arm)
        if rt is None:
            return {"CANCELLED"}
        names = rt.dna.definition.gui_control_names
        gui = faceboard.read_gui(board)
        pose = {n: float(gui[i]) for i, n in enumerate(names) if LS.is_mouth_control(n)}
        new = LS.set_shape(tbl, name, pose)
        try:
            Path(path).write_text(LS.dump_table(new), encoding="utf-8")
        except OSError as exc:
            self.report({"ERROR"}, f"Couldn't write {Path(path).name}: {exc}")
            return {"CANCELLED"}
        _shape_items["key"] = None
        self.report({"INFO"}, f"Stored the board's mouth as {name} in {Path(path).name} "
                              f"({len(new.shapes[name])} controls)")
        return {"FINISHED"}


class MFB_OT_lip_sync_save_shapes(bpy.types.Operator):
    """Write the mouth shapes table (the Shapes File's, or the built-in one) to a JSON file, and use that file from
    now on: edit it, or store shapes into it from the board"""
    bl_idname = "mfb.lip_sync_save_shapes"
    bl_label = "Save Shapes File"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "mouth_shapes.json"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        path = Path(bpy.path.abspath(self.filepath))
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            text = LS.dump_table(table(context))
        except LS.LipSyncError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            self.report({"ERROR"}, f"Couldn't write {path.name}: {exc}")
            return {"CANCELLED"}
        context.scene.mfb_lip_sync.shapes_file = str(path)
        _shape_items["key"] = None
        self.report({"INFO"}, f"Wrote the mouth shapes to {path}: it is the Shapes File now")
        return {"FINISHED"}


class MFB_PT_lip_sync(bpy.types.Panel):
    bl_label = "Lip Sync Shapes"
    bl_idname = "MFB_PT_lip_sync"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_parent_id = "MFB_PT_face"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return any(o.type == "ARMATURE" and o.get(rig.PROP_RIG) for o in bpy.data.objects)

    def draw(self, context):
        layout = self.layout
        s = context.scene.mfb_lip_sync
        layout.prop(s, "shapes_file")
        arm = character(context)
        row = layout.row(align=True)
        row.prop(s, "shape", text="")
        sub = row.row(align=True)
        sub.enabled = arm is not None
        sub.operator("mfb.lip_sync_show_shape", icon="HIDE_OFF")
        row = layout.row(align=True)
        row.enabled = arm is not None
        row.operator("mfb.lip_sync_store_shape", icon="FILE_TICK")
        layout.operator("mfb.lip_sync_save_shapes", icon="EXPORT")
        if arm is None:
            layout.label(text="Select a character's rig or face board", icon="INFO")


CLASSES = (MFB_LipSyncSettings, MFB_OT_lip_sync_import, MFB_OT_lip_sync_show_shape, MFB_OT_lip_sync_store_shape,
           MFB_OT_lip_sync_save_shapes, MFB_PT_lip_sync)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_lip_sync = PointerProperty(type=MFB_LipSyncSettings)


def unregister() -> None:
    del bpy.types.Scene.mfb_lip_sync
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Live RigLogic in Blender.

Each update: read the face board (or the raw control properties), blend in eye aim,
evaluate RigLogic, then write bones, shape keys, face-root attributes and wrinkle maps.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from . import meshio as MIO
from .build import FOLLOW
from ..core import eye_life as EL
from ..core.riglogic import RigLogic
from ..core.skeleton import euler_to_matrix
from ..core.space import Space
from ..dna.reader import read_dna
from . import faceboard

PROP_RIG = "mfb_rig"                # armature: True when RigLogic drives it
PROP_BOARD_NAME = "mfb_board"       # armature -> face board object name
PROP_AIM_NAME = "mfb_eye_aim"       # armature -> eye aim control (empty) name
PROP_LOD = "mfb_rig_lod"
PROP_LOD_PREVIEW = "mfb_game_lod_preview"   # armature, while the game LOD preview is on: {"lod", "kind", ...}
PROP_PREVIEW_OWNER = "mfb_game_lod_owner"   # the preview's collection and meshes: the armature whose preview it is
PROP_PREVIEWS = "mfb_game_lod_previews"     # scene: {preview id: armature} of the previews started in it
PROP_PREVIEW_HIDDEN = "mfb_game_lod_hidden"  # object the preview hid: {"owner", "scene", "layer_ids", "selected"}
PROP_PREVIEW_MESH = "mfb_game_lod_mesh"     # mesh object (and its mesh) built for the preview only: the preview's id
PROP_PREVIEW_KEYS = "mfb_game_lod_keys"     # set of shape keys: {id: 1} of the previews that recorded its weights
PROP_DRIVE = "mfb_drive"            # armature: "BOARD" or "RAW"
PROP_MAPS = "mfb_wrinkle_maps"      # armature: dict of wrinkle map values (for display)
PROP_BODY_DNA = "mfb_body_dna"      # armature: body DNA whose RigLogic (correctives, twist) runs live
PROP_BODY_RIG = "mfb_body_rig"      # armature: True to run the body RigLogic
PROP_MUTED = "mfb_muted_solvers"    # armature: list of muted RBF solver names
PROP_METRES = "mfb_metres"          # armature: True if assembled at 1 unit = 1 m, False at 1 unit = 1 cm
PROP_BOUND = "mfb_bound"            # mesh object bound to the rig by Bind to Body: not a face mesh
PROP_CORRECTIVES = "mfb_correctives"  # bound mesh: the shape keys (named after body poses) the body pose plays
PROP_ARKIT = "mfb_arkit_for"        # mesh object: an ARKit copy of this armature's head (arkit.py), not a face mesh
PROP_BAKE = "mfb_bake"              # armature: its bake (bake.py); its rigs don't run while it plays the bake
PROP_UNITS = "mfb_units_version"    # armature: 2 once a metre DNA in centimetres is built at 100 units per metre
UNITS_VERSION = 2
PROP_SEEDS_DONE = "mfb_seed_keys_done"  # armature: True once drop_seed_keys has nothing more to do (assembled from
                                        # 1.1.1, or it ran): keys on its face root are the user's
PROP_AIM_SWITCH = "look_at"         # aim control: 0 = board drives eyes, 1 = aim target drives eyes
PROP_FOLLOW = "follow_head"         # board / aim control: 0 = stay in world, 1 = follow head
PROP_EXTRA = "mfb_extra"            # bone: the chain of extra bones (extra_bones.py) it belongs to; never in the DNA
FACE_ROOT = "FACIAL_C_FacialRoot"
EYE_BONES = ("FACIAL_L_Eye", "FACIAL_R_Eye")
EYE_GUI = (("CTRL_L_eye.tx", "CTRL_L_eye.ty"), ("CTRL_R_eye.tx", "CTRL_R_eye.ty"))
EYE_YAW, EYE_PITCH = 40.0, 30.0     # degrees for a full (1.0) eye control
BLINK_GUI = ("CTRL_L_eye_blink.ty", "CTRL_R_eye_blink.ty")      # + shuts the eye, - widens it
# Blink and Eye Life (eye_life.py): an NLA track of the face rig's armature animates these properties of the armature
# object, and the rig puts them on top of what drives the face (the board, the eye aim or the raw attributes)
LIFE_TRACK = "MFB Blink and Eye Life"
LIFE_PROPS = ("mfb_life_blink", "mfb_life_look_x", "mfb_life_look_y")   # 0-1 shut; degrees left; degrees up


def extra_bones(arm) -> list[str]:
    """The bones added with Extra Bones (not the DNA's), in the rig's order."""
    return [b.name for b in arm.data.bones if b.get(PROP_EXTRA)]


def head_dna_path(arm) -> str:
    return arm.get("mfb_head_dna") or arm["mfb_dna_path"]


def dna_path(arm, kind: str) -> str:
    return head_dna_path(arm) if kind == "head" else arm[PROP_BODY_DNA]


def owner_key(obj) -> int | str:
    """Which object a cache entry belongs to. Not the name: an armature in another file, or one assembled again
    after the first was deleted, can have the same name and other DNA. Blender's session id is never given to
    another object in the session; the name is the fallback where Blender has no session id."""
    return getattr(obj, "session_uid", 0) or obj.name


def assembled_in_metres(arm, dna=None) -> bool:
    """Whether a character was assembled at 1 unit = 1 m (Units: Metres in the Character Assembler) or at
    1 unit = 1 cm. Assembly records it (PROP_METRES). A rig assembled before that is told by its skeleton against
    its DNA: the distance from each joint's bone to its parent's, over the length of the joint's DNA translation
    in metres, is about 1 in metres and 100 in centimetres (the median over the joints, so bones added or moved by
    hand don't count). Without the DNA, or with no joint to measure, metres (as before the units were recorded).

    Before PROP_UNITS, a DNA in metres was built at 1 unit per DNA metre in either unit, as in metres: such a rig
    keeps converting at that scale (its skeleton can't tell: on a combined rig the body owns the shared joints)."""
    if PROP_METRES in arm:
        if arm[PROP_METRES] or arm.get(PROP_UNITS, 1) >= UNITS_VERSION or dna is None:
            return bool(arm[PROP_METRES])
        return dna.descriptor.translation_unit == "m"
    if dna is not None and PROP_UNITS not in arm and dna.descriptor.translation_unit == "m":
        return True
    ratio = _skeleton_ratio(arm, dna) if dna is not None else None
    return ratio is None or ratio < 10.0


def _skeleton_ratio(arm, dna) -> float | None:
    """The median, over the DNA's joints, of each joint's bone-to-parent distance over the length of its DNA
    translation in metres: Blender units per metre the skeleton was built at. None with no joint to measure."""
    if arm.type != "ARMATURE":
        return None
    d = dna.definition
    bones = arm.data.bones
    metric = Space.for_dna(dna, True).s
    ratios = []
    for j, name in enumerate(d.joint_names):
        p = int(d.joint_parents[j])
        length = float(np.linalg.norm(d.neutral_translations[j])) * metric
        b, pb = bones.get(name), bones.get(d.joint_names[p]) if p != j else None
        if b is not None and pb is not None and length > 1e-6:
            ratios.append((b.head_local - pb.head_local).length / length)
    return float(np.median(ratios)) if ratios else None


def _identity(arm) -> int:
    """The armature object itself (kept across undo), whatever its name."""
    return getattr(arm, "session_uid", None) or arm.as_pointer()


def character_space(arm, dna) -> Space:
    """DNA space to this character's Blender space, in the units it was assembled in."""
    return Space.for_dna(dna, assembled_in_metres(arm, dna))


def preview_owner(state):
    """The armature a game LOD preview state names as the one previewing (None if it was deleted), or False when
    nothing is left to name it. A copy of a previewing armature carries the original's state (Blender points the
    copy's pointers to itself back at the copy, and at nothing else): the scene the preview started in names the
    original (a full copy of the scene names the copied armature, whose preview is its own); with that scene
    deleted, the preview's collection does, and with that deleted too, the marks of the meshes the preview hid."""
    scene, sid = state.get("scene"), state.get("id")
    started = scene.get(PROP_PREVIEWS) if scene is not None and sid is not None else None
    if started is not None and sid in started:
        return started[sid]
    coll = state.get("collection")
    if coll is not None and PROP_PREVIEW_OWNER in coll:
        return coll[PROP_PREVIEW_OWNER]
    marks = [mark for o in (state.get("hidden") or {}).values()
             if o is not None and (mark := o.get(PROP_PREVIEW_HIDDEN))]
    return marks[0].get("owner") if marks else False


def preview_state(arm):
    """The game LOD preview state of this armature, or None: its own, or one nothing names an armature for any more
    (each armature carrying it then previews on its own, and gives back its own copy of what the preview changed)."""
    state = arm.get(PROP_LOD_PREVIEW)
    if not state:
        return None
    owner = preview_owner(state)
    return state if owner is False or owner == arm else None


def preview_kind(state) -> str:
    """Which rig a game LOD preview state shows at its LOD: "head" (the Expression Editor's) or "body" (Body Game
    LOD). A state saved before the body had one is the face's."""
    return str(state.get("kind", "head"))


def rig_lod(arm, kind: str) -> int:
    """The LOD RigLogic evaluates: the rig's LOD, or the game LOD while the game LOD preview shows that rig."""
    preview = preview_state(arm)
    if preview and preview_kind(preview) == kind:
        return int(preview["lod"])
    return int(arm.get(PROP_LOD, 0))


def raw_attr_name(raw_name: str) -> str:
    """'CTRL_expressions.browDownL' -> 'browDownL' (the name Unreal reads as a curve).

    Other raw controls (joint quaternions such as 'neck_01.qx') keep their joint name: 'neck_01_qx'.
    """
    obj, _, attr = raw_name.partition(".")
    if not attr:
        return raw_name
    return attr if obj == "CTRL_expressions" else f"{obj}_{attr}"


def map_attr_name(map_name: str) -> str:
    return map_name.replace(".", "_")


class _Runtime:
    """Cached per-armature data so each update is numpy plus a few foreach_set calls."""

    def __init__(self, arm: bpy.types.Object, kind: str = "head", dna=None):
        self.kind = kind
        self.path = dna_path(arm, kind)
        if dna is None:
            dna = read_dna(self.path, geometry=False)
        self.dna = dna
        self.lod = rig_lod(arm, kind)
        preview = preview_state(arm)
        self.previewed = preview is not None and preview_kind(preview) == kind     # built for a game LOD preview
        self.written = None                 # (bone indices, location/rotation/scale rows) the rig last wrote
        self.rig = RigLogic(dna, self.lod)
        self.owner = _identity(arm)
        self.recorded = (arm.get(PROP_METRES), arm.get(PROP_UNITS))
        self.metres = assembled_in_metres(arm, dna)
        self.space = Space.for_dna(dna, self.metres)
        d = dna.definition
        names = d.joint_names
        bone_index = {pb.name: i for i, pb in enumerate(arm.pose.bones)}
        self.bone_count = len(arm.pose.bones)
        rows = [(j, bone_index[n]) for j, n in enumerate(names) if n in bone_index]
        self.joint_idx = np.array([r[0] for r in rows], np.intp)
        self.bone_idx = np.array([r[1] for r in rows], np.intp)
        rest_r = euler_to_matrix(d.neutral_rotations, degrees=dna.descriptor.rotation_unit == "degrees")
        self.rest_rt = np.transpose(rest_r[self.joint_idx], (0, 2, 1)).astype(np.float32)
        self.to_radians = np.float32(np.pi / 180 if self.rig.degrees else 1.0)
        self.driven = _driven(self.rig, names)[self.joint_idx]
        # bones whose rotation feeds RigLogic as a quaternion (RBF and twist/swing drivers)
        self.quat_bones = [bone_index.get(joint, -1) for joint, _ in self.rig.quat_inputs]
        self.solver_names = [s.name for s in self.rig.rbf.solvers]
        self.channel_names = d.blend_shape_channel_names
        self.raw_attrs = [raw_attr_name(n) for n in d.raw_control_names]
        self.map_attrs = [map_attr_name(n) for n in d.animated_map_names]
        self.map_short = [n.split(".")[-1] for n in d.animated_map_names]
        gui = {n: i for i, n in enumerate(d.gui_control_names)}
        self.eye_gui = [(gui.get(x, -1), gui.get(y, -1)) for x, y in EYE_GUI]
        self.blink_gui = [gui.get(n, -1) for n in BLINK_GUI]
        self._life_raw = None               # see life_controls()
        self.last_key: bytes | None = None
        self.mesh_keys: dict[str, np.ndarray] = {}
        self.key_names: dict[str, list[str]] = {}   # the shape keys each of mesh_keys was made for, in their order
        self.named = None                   # the game LOD preview this runtime has named its written bones for

    def key_map(self, mesh_obj) -> np.ndarray:
        cached = self.mesh_keys.get(mesh_obj.name)
        kb = mesh_obj.data.shape_keys.key_blocks
        names = kb.keys()
        # a map made for these keys in another order (one moved in the Shape Keys list), or for others (one removed
        # and one added) gives each key the weight of the one that had its place: it is made again. One put in
        # mesh_keys without its names (contact_sheet) is for the keys as they are now
        if cached is not None and self.key_names.setdefault(mesh_obj.name, names) != names:
            cached = None
        if cached is None or len(cached) != len(kb):
            # keys record their DNA channel at build time (names may be cut to 63 bytes);
            # keys made by hand fall back to a name match
            recorded = dict(mesh_obj.get("mfb_shape_channels", {}))
            lookup = {n: i for i, n in enumerate(self.channel_names)}
            cached = np.array([recorded.get(k.name, lookup.get(k.name, -1)) for k in kb], np.intp)
            self.mesh_keys[mesh_obj.name] = cached
            self.key_names[mesh_obj.name] = names
        return cached


def life_controls(rt: _Runtime) -> list:
    """The face's controls Blink and Eye Life moves, for Raw Attributes mode: per GUI control (a blink knob, an eye
    knob's x or y), (kind, gui index, the raw control its + side drives and that one's value at the knob's end, the
    same for its - side). Kind: "blink", "x" or "y". Read from the DNA's GUI to raw mapping once per runtime."""
    if rt._life_raw is None:
        rl = rt.rig
        base = rl.raw_from_gui(np.zeros(rl.gui_count, np.float32))
        out = []
        pairs = [("blink", i) for i in rt.blink_gui]
        pairs += [(k, i) for gx, gy in rt.eye_gui for k, i in (("x", gx), ("y", gy))]
        for kind, i in pairs:
            if i < 0:
                continue
            ends = []
            for end in (rl.gui_max[i], rl.gui_min[i]):
                g = np.zeros(rl.gui_count, np.float32)
                g[i] = end
                moved = np.nonzero(np.abs(rl.raw_from_gui(g) - base) > 1e-6)[0]
                ends.append((int(moved[0]), float(rl.raw_from_gui(g)[moved[0]])) if len(moved) == 1 else None)
            if ends[0] is not None:
                out.append((kind, i, ends[0], ends[1]))
        rt._life_raw = out
    return rt._life_raw


def life(arm) -> tuple[float, float, float] | None:
    """What Blink and Eye Life adds now (blink 0-1, look left and up in degrees), or None while its NLA track doesn't
    play (muted, its strip muted, removed, another track soloed, the armature's NLA off or in tweak mode) or adds
    nothing on this frame. A track that doesn't play leaves its properties at their last values: they don't count."""
    ad = arm.animation_data
    if ad is None or not ad.use_nla or ad.use_tweak_mode:
        return None
    track = ad.nla_tracks.get(LIFE_TRACK)
    if track is None or track.mute or (not track.is_solo and any(t.is_solo for t in ad.nla_tracks)):
        return None
    if not any(not st.mute for st in track.strips):
        return None
    values = tuple(float(arm.get(p, 0.0)) for p in LIFE_PROPS)
    return values if any(values) else None


def _life_gui(arm, rt: _Runtime, gui: np.ndarray) -> np.ndarray:
    """The GUI controls with Blink and Eye Life on top: the blink knobs pulled toward shut, the eye knobs turned."""
    now = life(arm)
    if now is None:
        return gui
    blink, x, y = now
    rl = rt.rig
    out = gui.copy()
    for i in rt.blink_gui:
        if i >= 0:
            out[i] = EL.with_blink(float(out[i]), blink, float(rl.gui_min[i]), float(rl.gui_max[i]))
    for gx, gy in rt.eye_gui:
        for i, offset in ((gx, x / EYE_YAW), (gy, y / EYE_PITCH)):
            if i >= 0:
                out[i] = EL.with_look(float(out[i]), offset, float(rl.gui_min[i]), float(rl.gui_max[i]))
    return out


_life_held: dict = {}       # armature (owner_key) -> the raw controls the Expression Editor posed its face in


def hold_life(arm) -> None:
    """Keep Blink and Eye Life off the face while its raw attributes stay as they are now: the Expression Editor
    poses the face in exact raw values, to show and measure an expression. Anything that changes them (a key on a
    new frame, an edit) lets it back."""
    _life_held[owner_key(arm)] = read_raw(arm, runtime(arm, "head")).tobytes()


def _life_raw(arm, rt: _Runtime, raw: np.ndarray) -> np.ndarray:
    """The raw controls with Blink and Eye Life on top (Raw Attributes mode). Each control pair a knob drives (blink
    and widen, look left and right, up and down) is read back as the knob's value, given the blink or the turn as on
    the board, and split into the pair again."""
    held = _life_held.get(owner_key(arm))
    if held is not None:
        if held == raw.tobytes():
            return raw
        del _life_held[owner_key(arm)]
    now = life(arm)
    if now is None:
        return raw
    blink, x, y = now
    rl = rt.rig
    out = raw.copy()
    for kind, i, (pi, pv), neg in life_controls(rt):
        lo, hi = float(rl.gui_min[i]), float(rl.gui_max[i])
        value = float(raw[pi]) / pv * hi if pv else 0.0
        if neg is not None and neg[1]:
            value -= float(raw[neg[0]]) / neg[1] * -lo
        if kind == "blink":
            value = EL.with_blink(value, blink, lo, hi)
        else:
            value = EL.with_look(value, x / EYE_YAW if kind == "x" else y / EYE_PITCH, lo, hi)
        out[pi] = max(value, 0.0) / hi * pv if hi else 0.0
        if neg is not None:
            out[neg[0]] = max(-value, 0.0) / -lo * neg[1] if lo else 0.0
    return out


def drop_life_from_root(arm) -> None:
    """Before the face goes from Face Board to Raw Attributes mode: the blink and look attributes of the face root
    as the board alone gives them. In Face Board mode the rig writes them with Blink and Eye Life on top (what Unreal
    reads); Raw Attributes mode starts from them, and would keep a blink or an eye jump of that frame for good."""
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    root = _face_root(arm)
    if board is None or root is None or arm.get(PROP_DRIVE, "BOARD") == "RAW" or not arm.get("mfb_head_dna"):
        return
    rt = runtime(arm, "head")
    raw = rt.rig.raw_from_gui(_eye_aim_gui(arm, rt, faceboard.read_gui(board)))
    for _, _, (pi, _), neg in life_controls(rt):
        for j in (pi, neg[0] if neg is not None else -1):
            if j >= 0:
                root[rt.raw_attrs[j]] = float(raw[j])


def raw_inputs(arm, rt: _Runtime) -> np.ndarray:
    """The raw controls the face rig reads in Raw Attributes mode: the face root's attributes, Blink and Eye Life on
    top."""
    return _life_raw(arm, rt, read_raw(arm, rt))


def _driven(rl: RigLogic, names: list[str]) -> np.ndarray:
    """Joints RigLogic writes, except driver joints (their rotation is its input): never overwritten."""
    driven = rl.driven_joints()
    name_index = {n: j for j, n in enumerate(names)}
    for joint, _ in rl.quat_inputs:
        if joint in name_index:
            driven[name_index[joint]] = False
    return driven


_runtimes: dict[str, _Runtime] = {}
_busy = False


def driven_bones(rt: _Runtime) -> set[int]:
    """Pose bone indices the runtime's RigLogic writes."""
    return set(rt.bone_idx[rt.driven].tolist())


def _other_bones(arm, kind: str) -> set[int]:
    """Bones the armature's other rig drives (body for the face, face for the body, on a combined skeleton)."""
    other = cached_runtime(arm, "body" if kind == "head" else "head")
    return driven_bones(other) if other is not None else set()


def pose_transforms(pb) -> list[float]:
    """The channels the rigs write: location, Euler rotation and scale (never the quaternion)."""
    return [*pb.location, *pb.rotation_euler, *pb.scale]


def set_pose_transforms(pb, values) -> None:
    v = list(values)
    pb.location, pb.rotation_euler, pb.scale = v[0:3], v[3:6], v[6:9]


def face_meshes(arm) -> list:
    """Meshes the face rig gives shape weights and wrinkle values: the head's, but those the game LOD preview has
    hidden, which keep theirs for when they're back, meshes Bind to Body bound to the rig (clothes, hair) and the
    ARKit copies of the head (their face moves by their own shape keys)."""
    state = preview_state(arm)
    hidden = {o for o in (state.get("hidden") or {}).values() if o is not None} if state else set()
    return [o for o in arm.children if o.type == "MESH" and o.get("mfb_role") != "body" and o not in hidden
            and PROP_BOUND not in o and PROP_ARKIT not in o]


def map_values(holder, attrs) -> dict:
    """The values an object or bone has for the given properties, and those it doesn't have."""
    attrs = list(attrs)
    return {"values": {a: holder[a] for a in attrs if a in holder and isinstance(holder[a], (int, float, str))},
            "absent": [a for a in attrs if a not in holder]}


def set_map_values(holder, saved: dict) -> None:
    for a, v in saved["values"].items():
        holder[a] = v
    for a in saved["absent"]:
        if a in holder:
            del holder[a]


def _record_meshes(preview, meshes, rt) -> None:
    """Record what the preview's rig is about to change on meshes it hasn't written yet, for game_lod.stop: the shape
    weights of each set of shape keys, by key name, with the mesh datablock it belongs to (linked copies share it),
    and the wrinkle values of each object. A set is marked with the id of each preview that recorded it, so a set
    made anew (on the same mesh, during the preview or after) is recorded, or left alone, as a set of its own.
    Meshes built for the preview (objects and datablocks) go away with it, or become the user's."""
    sid = preview.get("id", "")
    built = {o for o in (preview.get("built") or {}).values() if o is not None}
    for kind in ("keys", "maps"):
        if kind not in preview:
            preview[kind] = {}
    keys, maps = preview["keys"], preview["maps"]
    have = {e.get("mesh") for e in keys.values()}
    wrinkled = {e.get("object") for e in maps.values()}
    for o in meshes:
        me = o.data
        key = me.shape_keys
        marks = key.get(PROP_PREVIEW_KEYS, {}) if key is not None else {}
        if key is not None and me.get(PROP_PREVIEW_MESH) != sid and (me not in have or sid not in marks):
            # a copy of a mesh (Shift+D) made during the preview has a copy of its keys, and their mark naming the
            # weights recorded: it gets these back too
            copied = keys.get(marks[sid]) if sid in marks and isinstance(marks[sid], str) else None
            n = str(len(keys))
            keys[n] = {"mesh": me, "values": copied["values"].to_dict() if copied is not None
                       else {k.name: k.value for k in key.key_blocks}}
            if PROP_PREVIEW_KEYS not in key:
                key[PROP_PREVIEW_KEYS] = {}
            key[PROP_PREVIEW_KEYS][sid] = n
            have.add(me)
        if o.get("mfb_wrinkles") and o not in wrinkled and o not in built:
            maps[str(len(maps))] = {"object": o, **map_values(o, (f"wm_{a}" for a in rt.map_attrs))}
            wrinkled.add(o)


def face_maps(arm, rt) -> dict:
    """The wrinkle map values the face rig leaves on the face root (and which it hasn't) and on the armature."""
    root, maps = _face_root(arm), arm.get(PROP_MAPS)
    return {"root": map_values(root, rt.map_attrs) if root is not None else {"values": {}, "absent": []},
            "maps": maps.to_dict() if maps else {}}


def set_face_maps(arm, saved: dict) -> None:
    root = _face_root(arm)
    if root is not None:
        set_map_values(root, saved["root"])
    if saved["maps"]:
        arm[PROP_MAPS] = saved["maps"]
    elif PROP_MAPS in arm:
        del arm[PROP_MAPS]


def cached_runtime(arm, kind: str = "head") -> _Runtime | None:
    """The runtime last used for this rig, if any, without building one."""
    return _runtimes.get((owner_key(arm), kind))


def runtime(arm, kind: str = "head") -> _Runtime:
    key = (owner_key(arm), kind)
    rt = _runtimes.get(key)
    # an entry is per armature (owner_key), but its recorded units may have changed since it was read
    stale = rt is not None and (rt.owner != _identity(arm)
                                or (arm.get(PROP_METRES), arm.get(PROP_UNITS)) != rt.recorded)
    if (rt is None or stale or rt.path != dna_path(arm, kind) or rt.bone_count != len(arm.pose.bones)
            or rt.lod != rig_lod(arm, kind)):
        old = rt if rt is not None and not stale and rt.path == dna_path(arm, kind) \
            and rt.bone_count == len(arm.pose.bones) else None
        rt = _runtimes[key] = _Runtime(arm, kind)
        if old is not None and old.lod != rt.lod:
            _release_bones(arm, old, rt)
    muted = set(arm.get(PROP_MUTED, []))
    rt.rig.muted_solvers = {i for i, n in enumerate(rt.solver_names) if n in muted}
    return rt


def _release_bones(arm, old: _Runtime, new: _Runtime) -> None:
    """The rig's LOD changed (Face Rig LOD): bones RigLogic drove at the old LOD and doesn't at the new one go to
    rest, as in the game, instead of keeping the old LOD's last pose. Only a bone still as the old LOD last left it
    goes: one posed by hand since (while the rig didn't run, say) keeps that pose. Bones the armature's other rig
    drives (body or face, on a combined skeleton) stay as they are. The game LOD preview handles its own LOD switch
    (and gives the bones back when it ends), so this leaves it be."""
    if old.previewed or new.previewed or old.written is None:
        return
    pbs = arm.pose.bones
    written = dict(zip(old.written[0].tolist(), old.written[1]))
    for i in sorted(driven_bones(old) - driven_bones(new) - _other_bones(arm, new.kind)):
        was = written.get(i)
        if was is None or np.abs(np.float32(pose_transforms(pbs[i])) - was).max() > 1e-6:
            continue
        pbs[i].location = (0.0, 0.0, 0.0)
        pbs[i].rotation_euler = (0.0, 0.0, 0.0)
        pbs[i].scale = (1.0, 1.0, 1.0)


CONTROLLED = "MFB Controls"    # the Copy Transforms constraint a joint follows Body Animation Controls by
TURN_PREFIX = "MFB Finger "        # name of the Transformation constraints Finger Controls (fingers.py) turn joints with


def local_matrix(arm, pb) -> Matrix:
    """A bone's pose in its rest frame, as the rigs read it: its channels, or, for a joint that follows the Body
    Animation Controls (body_controls.py) or the body's armature (split skeletons), the pose its constraint gives it,
    as the depsgraph last evaluated it."""
    if not (controlled(pb) or follows_body(pb)):
        return pb.matrix_basis
    return arm.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space="LOCAL")


def controlled(pb) -> bool:
    """Whether a joint follows the Body Animation Controls now: its CONTROLLED constraint is on, with a target."""
    con = pb.constraints.get(CONTROLLED)
    return not (con is None or con.mute or con.influence <= 0.0 or con.target is None)


def follows_body(pb) -> bool:
    """Whether a joint of the head's armature takes its pose from the body's (split skeletons, build.follow_bones)."""
    con = pb.constraints.get(FOLLOW)
    return not (con is None or con.mute or con.influence <= 0.0 or con.target is None)


def added_turn(pb):
    """The rotation (a 3x3 Matrix) that the add-on's turn constraints (Finger Controls: Transformation constraints
    named TURN_PREFIX..., in local space, after the joint's own rotation) add to a joint, or None without one. Their
    angle is the driven value Blender left on the constraint at its last evaluation."""
    out = None
    for con in pb.constraints:
        if (con.type != "TRANSFORM" or not con.name.startswith(TURN_PREFIX) or con.mute or con.influence <= 0.0
                or con.map_to != "ROTATION" or con.mix_mode_rot != "AFTER" or con.owner_space != "LOCAL"):
            continue
        order = con.to_euler_order if con.to_euler_order != "AUTO" else "XYZ"
        r = Euler((con.to_min_x_rot, con.to_min_y_rot, con.to_min_z_rot), order).to_matrix()
        if con.influence < 1.0:
            r = Quaternion().slerp(r.to_quaternion(), con.influence).to_matrix()
        out = r if out is None else out @ r
    return out


def joint_rotation(arm, pb) -> Quaternion:
    """A joint's rotation relative to its rest frame, as RigLogic reads it. For a joint that follows the Body
    Animation Controls or the body's armature, the pose its constraints give it (local_matrix, which holds every constraint's effect, so
    nothing is added twice); else the pose bone's own, and the turns of its Finger Controls after it (added_turn), so
    the hand's helper joints follow the sliders too."""
    if controlled(pb) or follows_body(pb):
        return local_matrix(arm, pb).to_quaternion()
    q = pb.matrix_basis.to_quaternion()
    turn = added_turn(pb)
    return q if turn is None else (q.to_matrix() @ turn).to_quaternion()


def set_rotation(pb, q) -> None:
    """Give a pose bone the rotation `q` (a Quaternion) in the rotation mode it has: keys on it play on."""
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = q
    elif pb.rotation_mode == "AXIS_ANGLE":
        axis, angle = q.to_axis_angle()
        pb.rotation_axis_angle = (angle, *axis)
    else:
        pb.rotation_euler = q.to_euler(pb.rotation_mode)


def read_quats(arm, rt: _Runtime) -> np.ndarray:
    """Driver joint rotations relative to their neutral (rest) frame, as (x, y, z, w) (joint_rotation)."""
    out = np.tile(np.float32([0, 0, 0, 1]), (len(rt.quat_bones), 1))
    pbs = arm.pose.bones
    for i, b in enumerate(rt.quat_bones):
        if b >= 0:
            q = joint_rotation(arm, pbs[b])
            out[i] = (q.x, q.y, q.z, q.w)
    return out


def run_from(arm, kind: str, dna) -> None:
    """Run the rig from a DNA in memory (an edit not written yet), until forget() or a change runtime() checks for.
    The Expression Editor applies several shapes in a row with it: each is taken against the head the earlier ones
    made, new channels included."""
    _runtimes[(owner_key(arm), kind)] = _Runtime(arm, kind, dna)


def forget(arm, kind: str) -> None:
    """Drop the cached rig, so the next update reads the armature's DNA file again."""
    _runtimes.pop((owner_key(arm), kind), None)


def clear_cache() -> None:
    _runtimes.clear()
    _life_held.clear()


# --------------------------------------------------------------------------- inputs


def _face_root(arm):
    return arm.pose.bones.get(FACE_ROOT)


def read_raw(arm, rt: _Runtime) -> np.ndarray:
    root = _face_root(arm)
    raw = np.zeros(rt.rig.raw_count, np.float32)
    if root is not None:
        for i, attr in enumerate(rt.raw_attrs):
            raw[i] = float(root.get(attr, 0.0))
    return raw


def _eye_aim_gui(arm, rt: _Runtime, gui: np.ndarray) -> np.ndarray:
    """Blend the eye controls toward the eye aim target, by the board's look at switch knob (or, on
    boards made before it, the aim control's look_at property)."""
    points = aim_points(arm)
    if points is None:
        return gui
    weight = look_at(arm)
    if weight <= 0.0:
        return gui
    root_pb = _face_root(arm) or arm.pose.bones.get("head")
    if root_pb is None:
        return gui
    root_world = arm.matrix_world @ root_pb.matrix
    rest_root = root_pb.bone.matrix_local
    to_root = root_world.inverted()
    out = gui.copy()
    for side, bone_name, (gx, gy) in zip(("L", "R"), EYE_BONES, rt.eye_gui):
        eye = arm.data.bones.get(bone_name)
        if eye is None or gx < 0 or gy < 0:
            continue
        eye_local = rest_root.inverted() @ eye.head_local
        tgt_local = to_root @ points[side]
        d = rest_root.to_3x3() @ (tgt_local - eye_local)   # back in character axes at rest
        left, up, front = d.x, d.z, -d.y
        yaw = math.degrees(math.atan2(left, max(front, 1e-6)))
        pitch = math.degrees(math.atan2(up, math.hypot(left, front)))
        out[gx] = (1 - weight) * gui[gx] + weight * float(np.clip(yaw / EYE_YAW, -1, 1))
        out[gy] = (1 - weight) * gui[gy] + weight * float(np.clip(pitch / EYE_PITCH, -1, 1))
    return out


def aim_points(arm) -> dict | None:
    """Where each eye looks when Eyes Look at Aim is on: world positions per side ("L", "R"), from the
    board's eye aim bones, or from the eye aim objects of rigs made before them."""
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if faceboard.has_eye_aim(board):
        return {s: board.matrix_world @ board.pose.bones[n].head for s, n in faceboard.AIM_EYES.items()}
    aim = bpy.data.objects.get(arm.get(PROP_AIM_NAME, ""))
    if aim is None:
        return None
    by_side = {("L" if "_L_" in c.name else "R"): c for c in aim.children
               if c.name.startswith(("CTRL_L_eyeAim", "CTRL_R_eyeAim"))}
    return {s: by_side.get(s, aim).matrix_world.translation for s in ("L", "R")}


# --------------------------------------------------------------------------- outputs


def _write_outputs(arm, rt: _Runtime, res, write_raw: bool) -> None:
    pbs = arm.pose.bones
    preview = preview_state(arm)
    if preview is not None and preview_kind(preview) != rt.kind:
        preview = None
    if preview is not None and not preview.get("wrote") and rt.lod == int(preview["lod"]):
        # the game LOD preview's first write. Bones RigLogic drives at LOD 0 (which has every LOD's joints) or at
        # the character's own LOD, and not at the game LOD, go to rest as in the game, but bones the other rig
        # drives; what it changes is kept for game_lod.stop to give back (for meshes, see _record_meshes).
        before = set()
        for lod in {0, int(arm.get(PROP_LOD, 0))} - {rt.lod}:
            driven = _driven(RigLogic(rt.dna, lod), rt.dna.definition.joint_names)
            before |= set(rt.bone_idx[driven[rt.joint_idx]].tolist())
        released = sorted(before - driven_bones(rt) - _other_bones(arm, rt.kind))
        preview["pose"] = {pbs[i].name: pose_transforms(pbs[i]) for i in sorted(driven_bones(rt) | set(released))}
        preview["released"] = [pbs[i].name for i in released]
        if rt.kind == "head":
            preview["face_maps"] = face_maps(arm, rt)
        preview["wrote"] = True
        for i in released:
            pbs[i].location = (0.0, 0.0, 0.0)
            pbs[i].rotation_euler = (0.0, 0.0, 0.0)
            pbs[i].scale = (1.0, 1.0, 1.0)
    n = rt.bone_count
    loc = np.zeros(n * 3, np.float32); rot = np.zeros(n * 3, np.float32); scl = np.zeros(n * 3, np.float32)
    pbs.foreach_get("location", loc); pbs.foreach_get("rotation_euler", rot); pbs.foreach_get("scale", scl)
    loc = loc.reshape(n, 3); rot = rot.reshape(n, 3); scl = scl.reshape(n, 3)
    dl = res.joint_deltas[rt.joint_idx]
    b, drv = rt.bone_idx[rt.driven], rt.driven
    loc[b] = np.einsum("nij,nj->ni", rt.rest_rt[drv], dl[drv, 0:3] * np.float32(rt.space.s))
    rot[b] = dl[drv, 3:6] * rt.to_radians
    scl[b] = 1.0 + dl[drv, 6:9]
    pbs.foreach_set("location", loc.ravel()); pbs.foreach_set("rotation_euler", rot.ravel())
    pbs.foreach_set("scale", scl.ravel())
    rt.written = (b.copy(), np.concatenate([loc[b], rot[b], scl[b]], axis=1))
    if preview is not None and rt.lod == int(preview["lod"]):
        # what the preview's rig leaves, saved with the file: game_lod.stop gives back no bone posed since
        if rt.named != preview.get("id") or len(preview.get("out_bones", ())) != len(b):
            preview["out_bones"] = [pbs[int(i)].name for i in b]
            rt.named = preview.get("id")
        preview["out"] = np.concatenate([loc[b], rot[b], scl[b]], axis=1).ravel().tolist()
    if rt.kind == "body":
        arm.update_tag()
        return

    maps = {short: float(v) for short, v in zip(rt.map_short, res.animated_maps)}
    meshes = face_meshes(arm)
    if preview is not None and rt.lod == int(preview["lod"]):
        _record_meshes(preview, meshes, rt)
    write_meshes(rt, res, meshes)

    root = _face_root(arm)
    if root is not None:
        if write_raw:
            for attr, v in zip(rt.raw_attrs, res.controls[:rt.rig.raw_count]):
                root[attr] = float(v)
        for attr, v in zip(rt.map_attrs, res.animated_maps):
            root[attr] = float(v)
    arm[PROP_MAPS] = maps
    arm.update_tag()


def write_meshes(rt: _Runtime, res, meshes) -> None:
    """Give meshes the shape weights and wrinkle values of a face rig's result."""
    for obj in meshes:
        if obj.data.shape_keys:
            kmap = rt.key_map(obj)
            values = np.zeros(len(kmap), np.float32)
            ok = kmap >= 0
            values[ok] = res.blend_shapes[kmap[ok]]
            MIO.set_key_values(obj.data.shape_keys, values)
            obj.data.update_tag()
        if obj.get("mfb_wrinkles"):          # materials read wrinkle weights from the mesh object
            for attr, v in zip(rt.map_attrs, res.animated_maps):
                obj[f"wm_{attr}"] = float(v)
            obj.update_tag()


def _mute_key(rt: _Runtime) -> bytes:
    return ",".join(str(i) for i in sorted(rt.rig.muted_solvers)).encode()


PROP_EDITING = "mfb_pose_editing"   # armature: "body"/"head" while the Pose Editor holds that rig still


def update_body(arm: bpy.types.Object, force: bool = False) -> bool:
    """Body RigLogic: driver joint rotations -> RBF correctives and twist/swing joints."""
    if not (arm.get(PROP_BODY_RIG) and arm.get(PROP_BODY_DNA)) or arm.get(PROP_EDITING) == "body":
        return False
    rt = runtime(arm, "body")
    quats = read_quats(arm, rt)
    key = b"B" + quats.tobytes() + _mute_key(rt)
    if not force and key == rt.last_key:
        return False
    rt.last_key = key
    _write_outputs(arm, rt, rt.rig.evaluate_raw(np.zeros(rt.rig.raw_count, np.float32), quats), write_raw=False)
    drive_correctives(arm, rt)
    return True


def pose_weights(rt) -> dict[str, float]:
    """{pose name: weight} of the body's RBF poses as its rig last ran (muted solvers' at 0). A pose in several
    solvers counts its highest weight."""
    rbf, poses = rt.rig.rbf, rt.dna.rbf.poses if rt.dna.rbf is not None else []
    out: dict[str, float] = {}
    for si in rbf.active:
        s = rbf.solvers[si]
        w = rbf.last_weights.get(si) if si not in rt.rig.muted_solvers else None
        for i, p in enumerate(s.poses):
            name = poses[p].name
            out[name] = max(out.get(name, 0.0), float(w[i]) if w is not None and i < len(w) else 0.0)
    return out


def corrected_meshes(arm) -> list:
    """Meshes with clothing correctives (clothing_correctives.py) an Armature modifier on `arm` deforms."""
    return [o for o in bpy.data.objects if o.type == "MESH" and o.get(PROP_CORRECTIVES) and o.data.shape_keys
            and any(m.type == "ARMATURE" and m.object == arm and m.show_viewport for m in o.modifiers)]


def drive_correctives(arm, rt) -> None:
    """Give each clothing corrective of the meshes `arm` deforms its pose's weight: the fix plays as the body bends."""
    meshes = corrected_meshes(arm)
    if not meshes:
        return
    weights = pose_weights(rt)
    for o in meshes:
        blocks = o.data.shape_keys.key_blocks
        for name in o[PROP_CORRECTIVES]:
            kb = blocks.get(name)
            w = weights.get(name, 0.0)
            if kb is not None and abs(kb.value - w) > 1e-7:
                kb.value = w


def update_face(arm: bpy.types.Object, force: bool = False) -> bool:
    if not arm.get("mfb_head_dna") or arm.get(PROP_EDITING) == "head":
        return False
    rt = runtime(arm, "head")
    quats = read_quats(arm, rt)
    mode = arm.get(PROP_DRIVE, "BOARD")
    if mode == "RAW":
        raw = raw_inputs(arm, rt)
        key = b"R" + raw.tobytes() + quats.tobytes() + _mute_key(rt)
        if not force and key == rt.last_key:
            return False
        rt.last_key = key
        _write_outputs(arm, rt, rt.rig.evaluate_raw(raw, quats), write_raw=False)
        return True
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if board is None:
        return False
    gui = _life_gui(arm, rt, _eye_aim_gui(arm, rt, faceboard.read_gui(board)))
    key = b"G" + gui.tobytes() + quats.tobytes() + _mute_key(rt)
    if not force and key == rt.last_key:
        return False
    rt.last_key = key
    _write_outputs(arm, rt, rt.rig.evaluate_gui(gui, quats), write_raw=True)
    return True


class RigUpdateError(Exception):
    """A character's body or face rig failed to run (update_rig). `errors` lists (rig, exception): rig is "body" or
    "face"."""

    def __init__(self, errors: list[tuple[str, Exception]]):
        super().__init__("; ".join(f"{kind} rig: {exc}" for kind, exc in errors))
        self.errors = errors


def face_result(arm):
    """What this armature's face rig gives now, written nowhere: (runtime, result), or None when it doesn't run (no
    head DNA, held by the Pose Editor, no face board in Face Board mode)."""
    if not arm.get("mfb_head_dna") or arm.get(PROP_EDITING) == "head":
        return None
    rt = runtime(arm, "head")
    quats = read_quats(arm, rt)
    if arm.get(PROP_DRIVE, "BOARD") == "RAW":
        return rt, rt.rig.evaluate_raw(raw_inputs(arm, rt), quats)
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if board is None:
        return None
    return rt, rt.rig.evaluate_gui(_life_gui(arm, rt, _eye_aim_gui(arm, rt, faceboard.read_gui(board))), quats)


def baked(arm) -> bool:
    """True while the character plays its baked animation (bake.py): its rigs don't run until it is un-baked, so
    what plays is what renders without the add-on."""
    return bool(arm.get(PROP_BAKE))


BAKED_NOTE = "Playing baked animation: Un-bake to edit"     # the Face Rig panel's note on a baked row


def baked_message(arm) -> str:
    """Why a tool refuses a baked character: the panel's note, with the character's name."""
    return f"{arm.name}: {BAKED_NOTE} (Face Rig panel)"


def refuse_baked(cls, armature, allowed=()) -> None:
    """Make an editor operator class (by its execute) refuse a baked character, with baked_message, unless its
    bl_idname is in `allowed` (what only reads), or its bake_ok(context) says this run only reads.
    `armature(context)` gives the character it works on."""
    run = cls.__dict__.get("execute")
    if run is None or getattr(cls, "bl_idname", "") in allowed:
        return

    def execute(self, context):
        arm = armature(context)
        ok = getattr(self, "bake_ok", None)
        if arm is not None and baked(arm) and not (ok is not None and ok(context)):
            self.report({"ERROR"}, baked_message(arm))
            return {"CANCELLED"}
        return run(self, context)

    execute.__doc__ = run.__doc__
    cls.execute = execute


def update_rig(arm: bpy.types.Object, force: bool = False, baked_too: bool = False) -> bool:
    """Run the character's body and face rigs, each on its own: one that fails (its DNA file missing, say) doesn't
    keep the other from running. Once both have run, a RigUpdateError names each rig that failed. A baked character's
    rigs don't run (its bake plays), unless baked_too (a bake reads them)."""
    if baked(arm) and not baked_too:
        return False
    wrote, failed = False, []
    for kind, update in (("body", update_body), ("face", update_face)):
        try:
            wrote = update(arm, force) or wrote
        except Exception as exc:
            failed.append((kind, exc))
    if failed:
        raise RigUpdateError(failed) from failed[0][1]
    return wrote


def apply_gui(arm, gui: np.ndarray) -> None:
    """Evaluate a given GUI vector (used by tests and tools)."""
    rt = runtime(arm)
    _write_outputs(arm, rt, rt.rig.evaluate_gui(np.asarray(gui, np.float32), read_quats(arm, rt)), write_raw=True)


def setup_body_rig(arm: bpy.types.Object, body_dna_path: str, lod: int = 0) -> None:
    """Run the body DNA's RigLogic live: RBF correctives and twist/swing joints follow the body pose."""
    arm[PROP_BODY_DNA] = body_dna_path
    arm[PROP_BODY_RIG] = True
    if PROP_LOD not in arm:
        arm[PROP_LOD] = lod
    arm[PROP_RIG] = True
    rt = runtime(arm, "body")
    driven_names = {rt.dna.definition.joint_names[j] for j in np.nonzero(rt.rig.driven_joints())[0]}
    for pb in arm.pose.bones:
        if pb.name in driven_names:
            pb.rotation_mode = "XYZ"
    update_body(arm, force=True)


@bpy.app.handlers.persistent
def _on_update(*_args) -> None:
    global _busy
    if _busy:
        return
    _busy = True
    try:
        for arm in bpy.data.objects:
            if arm.type == "ARMATURE" and arm.get(PROP_RIG):
                try:
                    update_rig(arm)
                except Exception as exc:  # keep Blender responsive if one rig fails
                    print(f"[mfb] RigLogic update failed for {arm.name}: {exc}")
    finally:
        _busy = False


@contextmanager
def handlers_paused():
    """Keep the update handler from running rigs until the block ends: the frames a bake sets, say, would run every
    character's rigs at each one."""
    global _busy
    was = _busy
    _busy = True
    try:
        yield
    finally:
        _busy = was


# --------------------------------------------------------------------------- setup


def _add_switch(obj, prop: str, value: float, description: str) -> None:
    obj[prop] = value
    ui = obj.id_properties_ui(prop)
    ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description=description)


def follow_switch(arm, which: str):
    """The face board's follow head switch knob for 'board' or 'aim' (a pose bone), or None."""
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if board is None:
        return None
    name = faceboard.SWITCHES[0 if which == "board" else 1]
    return board.pose.bones.get(name) if name in board.get(faceboard.PROP_SWITCHES, []) else None


def look_switch(arm):
    """The face board's look at switch knob (a pose bone), or None on boards made before it."""
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if board is None:
        return None
    name = faceboard.SWITCHES[2]
    return board.pose.bones.get(name) if name in board.get(faceboard.PROP_SWITCHES, []) else None


def look_at(arm) -> float:
    """Eyes Look at Aim, 0 (the board drives the eyes) to 1 (the eyes look at the aim targets)."""
    switch = look_switch(arm)
    if switch is not None:
        return min(max(switch.location[1] / switch.id_data[faceboard.PROP_SWITCH_UNIT], 0.0), 1.0)
    aim = bpy.data.objects.get(arm.get(PROP_AIM_NAME, ""))
    return float(aim.get(PROP_AIM_SWITCH, 0.0)) if aim is not None else 0.0


def set_look_at(arm, value: float) -> None:
    switch = look_switch(arm)
    if switch is not None:
        switch.location[1] = value * switch.id_data[faceboard.PROP_SWITCH_UNIT]
        return
    aim = bpy.data.objects.get(arm.get(PROP_AIM_NAME, ""))
    if aim is not None:
        aim[PROP_AIM_SWITCH] = value


def follow_constraint(obj):
    """The Child Of constraint that makes the board or the eye aim follow the head, or None. The
    board's sits on its root bone (boards made before the switch knobs have it on the object), the
    eye aim's on its frame bone (given as a pose bone) or on the eye aim object."""
    if isinstance(obj, bpy.types.PoseBone):
        return obj.constraints.get("mfb_follow_head")
    root = obj.pose.bones.get(faceboard.ROOT) if obj.type == "ARMATURE" else None
    for owner in ((root, obj) if root is not None else (obj,)):
        con = owner.constraints.get("mfb_follow_head")
        if con is not None:
            return con
    return None


def _follow_head(obj, arm, bone_name: str, switch=None, owner=None) -> None:
    """Child Of the head bone, with influence driven by a face board switch knob (0 at its slider's
    start, 1 at its end), or else by the object's own follow_head property. On the board it goes on
    the root bone, as the board's own knob can't drive its object's transform (a dependency loop)."""
    if owner is None:
        owner = obj.pose.bones[faceboard.ROOT] if switch is not None and switch.id_data == obj else obj
    con = owner.constraints.new("CHILD_OF")
    con.owner_space = con.target_space = "WORLD"            # a bone's default is pose space
    con.name = "mfb_follow_head"
    con.target = arm
    con.subtarget = bone_name
    pb = arm.pose.bones[bone_name]
    con.inverse_matrix = (arm.matrix_world @ pb.bone.matrix_local).inverted()
    fc = con.driver_add("influence")
    drv = fc.driver
    var = drv.variables.new()
    var.name = "follow"
    if switch is not None:
        board = switch.id_data
        switch.location[1] = board[faceboard.PROP_SWITCH_UNIT]          # switched on
        var.targets[0].id = board
        var.targets[0].data_path = f'pose.bones["{switch.name}"].location[1]'
        drv.type = "SCRIPTED"
        drv.expression = f"follow / {board[faceboard.PROP_SWITCH_UNIT]!r}"
    else:
        _add_switch(obj, PROP_FOLLOW, 1.0, "1: follow the head bone. 0: stay where it is in the world")
        drv.type = "AVERAGE"
        var.targets[0].id = obj
        var.targets[0].data_path = f'["{PROP_FOLLOW}"]'


def _driven_by_switch(owner, path: str, switch, expression: str, index: int = -1) -> None:
    fc = owner.driver_add(path, index) if index >= 0 else owner.driver_add(path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    var = drv.variables.new()
    var.name = "v"
    var.targets[0].id = switch.id_data
    var.targets[0].data_path = f'pose.bones["{switch.name}"].location[1]'
    drv.expression = expression


def _look_lines(board, arm, collection) -> list:
    """A line from each eye to its ring, as Epic's look direction lines: two points, one hooked to the
    eye bone and one to the ring bone."""
    lines = []
    for side, eye in zip(("L", "R"), EYE_BONES):
        ring = board.pose.bones[faceboard.AIM_EYES[side]]
        ends = ((arm, arm.pose.bones[eye]), (board, ring))
        me = bpy.data.meshes.new(f"MFB_{side}_lookDirection")
        me.from_pydata([tuple(o.matrix_world @ pb.head) for o, pb in ends], [(0, 1)], [])
        obj = bpy.data.objects.new(f"MFB_{side}_lookDirection", me)
        collection.objects.link(obj)
        for i, (o, pb) in enumerate(ends):
            hook = obj.modifiers.new(f"{side}_{i}", "HOOK")
            hook.object, hook.subtarget = o, pb.name
            hook.vertex_indices_set([i])
            hook.matrix_inverse = (o.matrix_world @ pb.matrix).inverted()   # bound where it is now
            hook.falloff_type = "NONE"
        obj.hide_select = True
        obj.hide_render = True
        obj.show_in_front = True
        lines.append(obj)
    return lines


def _wire_eye_aim(board, arm, look, aim_follow, follow_bone, offsets: dict, drawing, lines=()) -> None:
    """Show the eye aim and the look lines only while the look at switch is on (as Epic's), let the
    convergence switch pull the rings to the frame's centre, and make the frame follow the head."""
    unit = board[faceboard.PROP_SWITCH_UNIT]
    hidden = f"v < {unit * 1e-3!r}"
    bones_hide = "hide" in bpy.types.PoseBone.bl_rna.properties        # Blender 5: on the pose bone
    names = [faceboard.AIM, *faceboard.AIM_EYES.values()]
    if faceboard.CONVERGENCE in board.pose.bones:
        names.append(faceboard.CONVERGENCE)
    for n in names:
        if bones_hide:
            _driven_by_switch(board, f'pose.bones["{n}"].hide', look, hidden)
        else:
            _driven_by_switch(board.data, f'bones["{n}"].hide', look, hidden)
    for obj in (drawing, *lines):
        if obj is not None:
            _driven_by_switch(obj, "hide_viewport", look, hidden)
    conv = board.pose.bones.get(faceboard.CONVERGENCE)
    if conv is not None:
        cu = conv[faceboard.PROP_SWITCH_UNIT]
        for side, dx in offsets.items():
            _driven_by_switch(board, f'pose.bones["{faceboard.AIM_OFFSET[side]}"].location', conv,
                              f"-v / {cu!r} * {dx!r}", index=0)
    if follow_bone:
        _follow_head(board, arm, follow_bone, aim_follow, owner=board.pose.bones[faceboard.AIM])


def build_eye_aim(arm, collection, eye_distance: float = 0.35, size: float = 1.0) -> bpy.types.Object | None:
    """Eye aim controls of rigs whose board has no eye aim bones: empties, a centre control in front
    of the face with one target per eye, and a look_at switch on the centre one. `eye_distance` is in
    metres; `size` is the scene units per metre."""
    eyes = [arm.data.bones.get(n) for n in EYE_BONES]
    if not all(eyes):
        return None
    mw = arm.matrix_world
    left, right = mw @ eyes[0].head_local, mw @ eyes[1].head_local
    centre = (left + right) / 2 + Vector((0.0, -eye_distance * size, 0.0))
    c = bpy.data.objects.new("CTRL_C_eyesAim", None)
    c.empty_display_type = "CIRCLE"
    c.empty_display_size = 0.04 * size
    c.rotation_euler = (math.pi / 2, 0, 0)
    c.location = centre
    collection.objects.link(c)
    _add_switch(c, PROP_AIM_SWITCH, 0.0, "1: the eyes look at the aim targets. 0: the face board drives the eyes")
    for side, eye_pos in (("L", left), ("R", right)):
        t = bpy.data.objects.new(f"CTRL_{side}_eyeAim", None)
        t.empty_display_type = "SPHERE"
        t.empty_display_size = 0.012 * size
        collection.objects.link(t)
        t.parent = c
        # c is turned 90° about X, so its local X is still world X
        t.location = Vector((eye_pos.x - centre.x, 0.0, 0.0))
    c.lock_rotation = (True, True, True)
    return c


def setup_rig(arm: bpy.types.Object, collection: bpy.types.Collection, lod: int = 0,
              size: float = 1.0) -> bpy.types.Object:
    """Create the face board, eye aim controls and face-root attributes; switch on live RigLogic. `size` is the
    scene units per metre the character was assembled at (100 in centimetres): the board, its place beside the
    face and the eye aim's distance from the eyes scale with it."""
    dna = read_dna(head_dna_path(arm), geometry=False)
    rl = RigLogic(dna, lod)
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    root_bone = arm.data.bones.get(FACE_ROOT) or arm.data.bones[0]
    origin = arm.matrix_world @ root_bone.head_local
    origin.x += 0.25 * size
    origin.z += 0.12 * size
    board = faceboard.build_faceboard(f"{arm.name}_faceboard", dna.definition.gui_control_names,
                                      rl.gui_min, rl.gui_max, collection, origin, size)
    arm[PROP_BOARD_NAME] = board.name
    arm[PROP_LOD] = lod
    arm[PROP_DRIVE] = "BOARD"

    # face-root attributes Unreal reads as animation curves (export_ue.bake_face_curves reads them on each frame).
    # Not keyed: a key would put each one back at its value on every frame change, and in Raw Attributes mode a value
    # set without one (Preview Selected, a bookmark, by hand) would last until the next frame change or render (#105)
    root = _face_root(arm)
    if root is not None:
        for name in dna.definition.raw_control_names:
            root[raw_attr_name(name)] = 0.0
        for name in dna.definition.animated_map_names:
            root[map_attr_name(name)] = 0.0

    follow_bone = "head" if "head" in arm.pose.bones else (FACE_ROOT if root is not None else None)
    look = look_switch(arm)
    eyes = [arm.data.bones.get(n) for n in EYE_BONES]
    if look is not None and all(eyes):
        # the eye aim as bones of the board, picked in Pose Mode with the knobs
        mw = arm.matrix_world
        left, right = mw @ eyes[0].head_local, mw @ eyes[1].head_local
        made = faceboard.build_eye_aim(board, (left + right) / 2 + Vector((0.0, -0.35 * size, 0.0)), left, right,
                                       collection)
        bpy.context.view_layer.update()
        lines = _look_lines(board, arm, collection)
        _wire_eye_aim(board, arm, look, follow_switch(arm, "aim"), follow_bone, made["offsets"], made["drawing"], lines)
        aim = None
    else:
        aim = build_eye_aim(arm, collection, size=size)
        if aim is not None:
            arm[PROP_AIM_NAME] = aim.name
    if follow_bone:
        bpy.context.view_layer.update()
        _follow_head(board, arm, follow_bone, follow_switch(arm, "board"))
        if aim is not None:
            _follow_head(aim, arm, follow_bone, follow_switch(arm, "aim"))

    arm[PROP_RIG] = True
    arm[PROP_SEEDS_DONE] = True                 # no seed keys: keys on the face root from now on are the user's
    forget(arm, "head")
    update_rig(arm, force=True)
    return board


# --------------------------------------------------------------------------- keys


def key_face_root(arm, frame: int | None = None) -> int:
    """Key every raw control and wrinkle map attribute on the face root."""
    root = _face_root(arm)
    if root is None:
        return 0
    frame = bpy.context.scene.frame_current if frame is None else frame
    count = 0
    for key in list(root.keys()):
        if isinstance(root[key], float):
            root.keyframe_insert(f'["{key}"]', frame=frame, group=FACE_ROOT)
            count += 1
    return count


def slot_fcurves(action, slot):
    """The F-curve collection that animates the slot of `action` assigned to an ID (or an NLA strip), None without
    one. Blender 4.4 and later have slotted actions: there `action.fcurves`, while it exists (up to 4.5), is the
    first slot's only, so the assigned slot's channel bag is read whenever the action has slots."""
    if action is None:
        return None
    if hasattr(action, "slots"):
        try:
            from bpy_extras.anim_utils import action_get_channelbag_for_slot
            bag = action_get_channelbag_for_slot(action, slot)
        except (ImportError, RuntimeError, TypeError):
            bag = None
        if bag is not None:
            return bag.fcurves
        if slot is not None or len(action.slots):
            return None
    return action.fcurves if hasattr(action, "fcurves") else None     # before 4.4: no slots


def nla_strips(strips):
    """NLA strips, the strips inside meta strips too."""
    for st in strips:
        yield st
        if st.type == "META":
            yield from nla_strips(st.strips)


def animated_paths(obj) -> set[str]:
    """The data paths of `obj` its own animation gives values: its action, its NLA strips and its drivers."""
    ad = obj.animation_data
    if ad is None:
        return set()
    plays = [(ad.action, getattr(ad, "action_slot", None))]
    plays += [(s.action, getattr(s, "action_slot", None)) for t in ad.nla_tracks for s in nla_strips(t.strips)]
    return {fc.data_path for act, slot in plays for fc in slot_fcurves(act, slot) or ()} | {
        fc.data_path for fc in ad.drivers}


def face_to_take(arm) -> None:
    """Switch the face to Raw Attributes for a take keyed on its raw controls. The controls without a key go to
    neutral: a pose left on the face board, or a blink of this frame, would else stay under the whole take."""
    drop_seed_keys(arm)
    root = _face_root(arm)
    if root is not None:
        keyed = animated_paths(arm)
        for attr in runtime(arm, "head").raw_attrs:
            if "_q" not in attr and f'{root.path_from_id()}["{attr}"]' not in keyed:     # _q: joint rotations
                root[attr] = 0.0
    arm[PROP_DRIVE] = "RAW"


def _plays_elsewhere(arm, action, slot, own_strips: bool = True) -> bool:
    """True when something but `arm`'s own action plays that slot of `action`: another datablock's action, or an NLA
    strip (of `arm` too, unless own_strips is off). Editing its F-curves would change that animation as well."""
    for idb in bpy.data.user_map(subset={action}).get(action, ()):
        ad = getattr(idb, "animation_data", None)
        if ad is None:
            return True                         # held some other way: leave it
        plays = [(st.action, getattr(st, "action_slot", None)) for t in ad.nla_tracks for st in nla_strips(t.strips)]
        if idb != arm:
            plays.append((ad.action, getattr(ad, "action_slot", None)))
        elif not own_strips:
            continue
        if any(a == action and s == slot for a, s in plays):
            return True
    return False


def drop_seed_keys(arm) -> int:
    """Remove the keys assembly put on the face root before 1.1.1: every float attribute keyed once, at frame 0, at
    the neutral face's value (0, but 1 for the w of a joint's quaternion: head_qw, neck_01_qw, ...). On each frame
    change and render they put every attribute back, so in Raw Attributes mode a value set without a key (Preview
    Selected, a bookmark, by hand) didn't last (#105).

    Runs once per rig (PROP_SEEDS_DONE; a rig assembled from 1.1.1 has it already), and only when the rig's own
    action keys every float attribute of the face root, as assembly did. Of those F-curves it removes the ones still
    as assembly left them; one keyed elsewhere, at another value or with a modifier is the user's and stays. An
    action that plays elsewhere too (another datablock, an NLA strip) or is linked from a library is left as it is,
    to be looked at again next time, as is a linked or overridden rig. Gives how many F-curves went."""
    if arm.get(PROP_SEEDS_DONE) or arm.library is not None or arm.override_library is not None:
        return 0
    ad = arm.animation_data
    action = ad.action if ad is not None else None
    slot = getattr(ad, "action_slot", None) if ad is not None else None
    fcurves = slot_fcurves(action, slot)
    if fcurves is not None and (action.library is not None or _plays_elsewhere(arm, action, slot)):
        return 0
    root = _face_root(arm)
    gone = 0
    if fcurves is not None and root is not None:
        path = f'pose.bones["{FACE_ROOT}"]["{{}}"]'.format
        curves = {fc.data_path: fc for fc in fcurves}
        attrs = [k for k in root.keys() if isinstance(root[k], float)]
        if attrs and all(path(k) in curves for k in attrs):
            for k in attrs:
                fc = curves[path(k)]
                if (len(fc.keyframe_points) == 1 and not len(fc.modifiers)
                        and tuple(fc.keyframe_points[0].co) == (0.0, 1.0 if k.endswith("_qw") else 0.0)):
                    fcurves.remove(fc)
                    gone += 1
    arm[PROP_SEEDS_DONE] = True
    return gone


def key_face_board(arm, frame: int | None = None) -> int:
    """Key every face board knob (and the eye aim controls) at a frame."""
    frame = bpy.context.scene.frame_current if frame is None else frame
    count = 0
    board = bpy.data.objects.get(arm.get(PROP_BOARD_NAME, ""))
    if board is not None:
        for pb in board.pose.bones:
            locked = tuple(pb.lock_location)
            for axis in range(3):
                if not locked[axis]:
                    pb.keyframe_insert("location", index=axis, frame=frame, group=pb.name)
                    count += 1
    aim = bpy.data.objects.get(arm.get(PROP_AIM_NAME, ""))
    if aim is not None:
        if PROP_AIM_SWITCH in aim:
            aim.keyframe_insert(f'["{PROP_AIM_SWITCH}"]', frame=frame)
        for obj in (aim, *aim.children):
            obj.keyframe_insert("location", frame=frame)
            count += 1
    return count


def _hold_edits() -> None:
    """Before a reopened file's first evaluation: bones of a running game LOD preview posed by hand since its last
    write (saved with the file) are recorded (state["held"]), so that game_lod.stop gives them that pose back, as it
    would have had the preview ended before saving."""
    for arm in bpy.data.objects:
        state = preview_state(arm) if arm.type == "ARMATURE" else None
        if state is None:
            continue
        names = list(state.get("out_bones", []))
        out = np.asarray(state.get("out", []), np.float32)
        if not names or out.size != 9 * len(names):
            continue
        held = state["held"].to_dict() if "held" in state else {}
        for name, was in zip(names, out.reshape(-1, 9)):
            pb = arm.pose.bones.get(name)
            if pb is not None and np.abs(np.float32(pose_transforms(pb)) - was).max() > 1e-6:
                held[name] = pose_transforms(pb)
        if held:
            state["held"] = held


@bpy.app.handlers.persistent
def _on_load(*_args) -> None:
    """A newly opened file has new objects: drop cached rigs, then evaluate once. A face in Raw Attributes mode loses
    the keys assembly used to put on its face root (drop_seed_keys)."""
    clear_cache()
    for arm in bpy.data.objects:
        if arm.type == "ARMATURE" and arm.get(PROP_RIG) and arm.get(PROP_DRIVE) == "RAW" and not baked(arm):
            drop_seed_keys(arm)
    _hold_edits()
    _on_update()


_HANDLERS = (("depsgraph_update_post", _on_update), ("frame_change_post", _on_update), ("load_post", _on_load))


def register() -> None:
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn not in handlers:
            handlers.append(fn)


def unregister() -> None:
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
    clear_cache()

"""Ready for Unreal Check: find what would go wrong in Unreal before Export to Unreal writes anything.

Check, in the Export to Unreal panel, looks at the character the export would take, with the export's default
settings (every mesh the rig deforms, the scene's frames), and lists one line per check: an error, a warning or fine
(core/unreal_check.py holds the rules and the messages). Select selects what a line is about: the meshes, or in Edit
Mode the vertices of the exported meshes that won't follow the rig. Fix shows only where the fix is safe: pick the character, turn on
Combine Skeletons for the next assembly, set the scene's frame range to the face keys.

Export to Unreal runs the same check with the settings it was given, keeps the result for the panel, and reports
what it found as a warning. It never stops an export: the export stops only where it always did.

The check reads the DNA files the export would read, from disk as the export does (not the working DNA the editors
hold, which may be older than the file), and changes nothing in the scene; the results are kept on the scene
(Scene.mfb_unreal_check) until the next check.
"""
from __future__ import annotations

import math
import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty

from ..core import dna_edit as E
from ..core import expression as X
from ..core import unreal_check as U
from ..core.space import Space
from ..dna.reader import read_dna
from . import export_ue, faceboard, game_lod, pose_ui, rig
from .build import FOLLOW, PROP_DNA_PATH, PROP_MESH_INDEX, PROP_ROLE, SHAPE_CHANNELS, joint_rest_matrices


@dataclass
class Options:
    """What the export writes, as Export to Unreal's settings say. The defaults are the panel's Check."""
    character: bool = True                 # Character FBX
    animation: bool = True                 # Face Animation Curves
    dna: bool = True                       # DNA Files
    skeleton: str = "FULL"                 # FULL, or BODY: Body Only
    selected: list | None = None           # Selected Meshes Only: the selected objects
    frame_start: int = -1                  # -1: the scene's
    frame_end: int = -1
    body_animation: bool | None = None     # Body Animation; None: not known yet, the panel's Check
    chosen: bool = False                   # the rig was picked, not taken as the first by name
    dnas: list | None = None               # the DNA files the export wrote ("head", "body"); None: not known yet


# --------------------------------------------------------------------------- characters


def character_groups(scene=None) -> list[list]:
    """The file's characters (a scene's, given one): the assembled rigs, with a character's two skeletons (Combine
    Skeletons off: the head follows the body) in one group. Each group by name, the groups by their first name."""
    rigs = sorted((o for o in (scene.objects if scene is not None else bpy.data.objects)
                   if export_ue.is_character_rig(o)), key=lambda o: o.name)
    root = {r: r for r in rigs}

    def find(r):
        while root[r] is not r:
            r = root[r]
        return r
    for r in rigs:
        leader = next((c.target for pb in (r.pose.bones if r.pose else ()) for c in pb.constraints
                       if c.type == "COPY_TRANSFORMS" and c.name.startswith(FOLLOW) and c.target in root), None)
        if leader is not None:
            root[find(r)] = find(leader)
    groups: dict = {}
    for r in rigs:
        groups.setdefault(find(r), []).append(r)
    return sorted(groups.values(), key=lambda g: g[0].name)


def in_scene(obj, scene) -> bool:
    return obj is not None and scene.objects.get(obj.name) is obj


def picked(context):
    """The rig picked in the panel's Character, or None: an assembled rig of this scene (the export takes this
    scene's meshes and frames, so a rig of another scene would be exported without them)."""
    arm = context.scene.mfb_unreal_check.armature
    return arm if export_ue.is_character_rig(arm) and in_scene(arm, context.scene) else None


def panel_rig(context):
    """(rig, chosen): Character's rig, else the one Export to Unreal takes, the scene's first by name."""
    arm = picked(context)
    if arm is not None:
        return arm, True
    return export_ue.first_rig(context.scene), False


# --------------------------------------------------------------------------- what the checks look at


class _DNAs:
    """The DNA files the check reads, each once, from disk: what the export reads too. The working DNA the editors
    keep in memory isn't used: it is read again only when the rig points at another file, so it can be older than
    a file replaced at the same path."""

    def __init__(self):
        self.cache = {}

    @staticmethod
    def exists(path) -> bool:
        return bool(path) and Path(bpy.path.abspath(str(path))).is_file()

    _READS = ({"geometry": False, "blend_shapes": False}, {"blend_shapes": False}, {})

    def get(self, path, depth: int = 1):
        """The DNA, or None when it is missing or can't be read. depth: 0 the definition and behaviour only, 1 the
        meshes too, 2 their blend shapes too. A deeper read already made serves a shallower one."""
        key = os.path.normcase(os.path.abspath(bpy.path.abspath(str(path))))
        had = self.cache.get(key)
        if had is None or (not isinstance(had[1], Exception) and had[0] < depth):
            try:
                had = (depth, read_dna(bpy.path.abspath(str(path)), **self._READS[depth]))
            except Exception as exc:        # missing, not a DNA, or a version the reader doesn't know
                had = (depth, exc)
            self.cache[key] = had
        return None if isinstance(had[1], Exception) else had[1]


def kept_bones(arm, skeleton: str) -> set | None:
    """The bones whose weights the FBX keeps: None for all of the rig's; with Body Only, the body DNA's joints and
    the bones above them (export_ue.lost_weights). None too when the body DNA can't give them: the export refuses
    Body Only then, and says why."""
    if skeleton != "BODY":
        return None
    try:
        return export_ue._with_parents(arm, export_ue.body_joints(arm) + rig.extra_bones(arm))
    except ValueError:
        return None


def unweighted(obj, arm, skinned: bool | None = None, bones=None) -> np.ndarray:
    """Which vertices of a mesh won't follow the rig in the FBX: all of them when it isn't skinned to the rig, else
    those with no weight on any of its bones (bones: only these, the ones the FBX keeps; see kept_bones)."""
    n = len(obj.data.vertices)
    if not (export_ue.skinned(obj, arm, strict=True) if skinned is None else skinned):
        return np.ones(n, bool)
    bones = arm.data.bones if bones is None else bones
    deform = {vg.index for vg in obj.vertex_groups if vg.name in bones}
    return np.fromiter((not any(g.weight > 0 and g.group in deform for g in v.groups) for v in obj.data.vertices),
                       bool, n)


def _spans(id_data, accept) -> list[tuple[float, float]]:
    """The frames the animation of `id_data` keys on F-curves that `accept(data_path, array_index)` takes: its
    action's first and last key, and each NLA strip that plays such F-curves. Muted ones don't count."""
    ad = getattr(id_data, "animation_data", None)
    if ad is None:
        return []
    out = []
    keys = [k.co.x for fc in rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) or ()
            if not fc.mute and accept(fc.data_path, fc.array_index) for k in fc.keyframe_points]
    if keys:
        out.append((min(keys), max(keys)))
    for track in ad.nla_tracks:
        if track.mute:
            continue
        for strip in rig.nla_strips(track.strips):
            fcurves = rig.slot_fcurves(strip.action, getattr(strip, "action_slot", None)) if strip.action else None
            if not strip.mute and any(not fc.mute and accept(fc.data_path, fc.array_index) and len(fc.keyframe_points)
                                      for fc in fcurves or ()):
                out.append((strip.frame_start, strip.frame_end))
    return out


_TRANSFORMS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


def _bone_path(path: str) -> tuple[str, str]:
    """'pose.bones["CTRL_C_jaw"].location' -> ("CTRL_C_jaw", "location"); ("", "") for any other path."""
    if not path.startswith('pose.bones["'):
        return "", ""
    name, _, rest = path[len('pose.bones["'):].partition('"]')
    return name, rest.lstrip(".")


def face_keys(arm, raw_names=None) -> tuple[int, int] | None:
    """The first and last frame the face is keyed at, in what drives it, and only there: the face board's knobs on
    the axes they move (the GUI controls and the switches), the eye aim (its bones on the board, or the eye aim
    objects of older rigs) while the eyes may look at it, or the raw attributes on the face root (Raw Attributes;
    raw_names: their names, None for every custom property of the face root), and Blink and Eye Life's track (in
    either mode). None without keys."""
    life = {f'["{p}"]' for p in rig.LIFE_PROPS}
    life_spans = _spans(arm, lambda p, i: p in life)
    if arm.get(rig.PROP_DRIVE, "BOARD") == "RAW":
        names = None if raw_names is None else {rig.raw_attr_name(n) for n in raw_names}

        def raw(path, index):
            bone, rest = _bone_path(path)
            if bone != rig.FACE_ROOT or not rest.startswith('["') or not rest.endswith('"]'):
                return False
            return names is None or rest[2:-2] in names
        spans = _spans(arm, raw)
    else:
        board = bpy.data.objects.get(arm.get(rig.PROP_BOARD_NAME, ""))
        aim = bpy.data.objects.get(arm.get(rig.PROP_AIM_NAME, ""))
        spans = []
        knobs, switches = set(), set()
        if board is not None:
            bones = board.pose.bones
            flat = list(board.get(faceboard.PROP_GUI_MAP, []))
            knobs = {(bones[int(b)].name, int(axis)) for b, axis in zip(flat[::2], flat[1::2])
                     if 0 <= int(b) < len(bones)}
            switches = set(board.get(faceboard.PROP_SWITCHES, [])) | {faceboard.CONVERGENCE}
        look = faceboard.SWITCHES[2]
        # the eye aim drives the eyes only while Eyes Look at Aim is on somewhere: now, or keyed
        looks = rig.look_at(arm) > 0 or any(
            _spans(o, lambda p, i: _bone_path(p) == (look, "location") or p == f'["{rig.PROP_AIM_SWITCH}"]')
            for o in (board, aim) if o is not None)
        aim_bones = {faceboard.AIM, *faceboard.AIM_EYES.values()} if looks else set()

        def on_board(path, index):
            bone, prop = _bone_path(path)
            return ((bone, index) in knobs and prop == "location" or bone in switches and prop == "location"
                    or bone in aim_bones and prop in _TRANSFORMS)
        if board is not None:
            spans += _spans(board, on_board)
        if aim is not None and looks:            # rigs made before the eye aim was on the board
            for o in (aim, *aim.children):
                spans += _spans(o, lambda p, i: p in _TRANSFORMS or p == f'["{rig.PROP_AIM_SWITCH}"]')
    spans += life_spans
    if not spans:
        return None
    return math.floor(min(a for a, _ in spans)), math.ceil(max(b for _, b in spans))


def _characters(context, arm, opts) -> U.Line:
    groups = character_groups(context.scene)          # the export takes a rig of this scene only
    pick = ""
    if len(groups) > 1 and not opts.chosen:
        active = context.view_layer.objects.active
        rigs = export_ue._rigs_of(active) if active is not None else set()
        pick = next(iter(rigs)).name if len(rigs) == 1 else ""
    return U.characters(len(groups), arm.name, opts.chosen, pick)


def _skeletons(arm) -> U.Line:
    group = next((g for g in character_groups() if arm in g), [arm])
    partner = next((r.name for r in group if r is not arm), "")
    role = arm.get(PROP_ROLE) or ("head" if not export_ue.body_dna_path(arm) else
                                  "body" if not arm.get("mfb_head_dna") else "combined")
    return U.skeletons(arm.name, role, partner)


def _clothes(scene, arm, meshes, skipped, opts) -> U.Line:
    if not opts.character:
        return U.clothes(arm.name, [], {}, [], written=False)
    from .bind import PROP_GARMENT
    bones = kept_bones(arm, opts.skeleton)
    unskinned, weightless = [], {}
    for m in meshes:
        if not export_ue.skinned(m, arm, strict=True):
            unskinned.append(m.name)
        elif n := int(unweighted(m, arm, skinned=True, bones=bones).sum()):
            weightless[m.name] = n
    # with Selected Meshes Only, the selected meshes the rig doesn't deform are what this export leaves out
    left_out = [] if opts.selected is not None else sorted(
        o.name for o in scene.objects if o.type == "MESH" and (rig.PROP_BOUND in o or PROP_GARMENT in o)
        and not o.get(game_lod.PROP_BUILT) and not export_ue._rigs_of(o))
    return U.clothes(arm.name, unskinned, weightless, left_out, omitted=[o.name for o in skipped],
                     body=bones is not None)


def _meshes(arm, meshes, dnas, opts) -> U.Line:
    if not opts.character:
        return U.meshes({}, [], written=False)
    changed, unmatched = {}, []
    for m in meshes:
        if PROP_MESH_INDEX not in m:
            continue
        role = m.get(PROP_ROLE)
        path = (arm.get("mfb_head_dna") if role == "head" else export_ue.body_dna_path(arm) if role == "body"
                else "") or m.get(PROP_DNA_PATH)
        d = dnas.get(path) if dnas.exists(path) else None
        if d is None:                       # the DNA line says why
            continue
        mi = int(m[PROP_MESH_INDEX])
        src = d.meshes[mi] if 0 <= mi < len(d.meshes) else None
        if src is None:
            unmatched.append(m.name)
        elif len(src.positions) != len(m.data.vertices):
            changed[m.name] = (len(m.data.vertices), len(src.positions))
    return U.meshes(changed, unmatched)


def _reads(arm, meshes, opts) -> dict:
    """What the export reads and writes of the head and body, as export_unreal() decides it: {"head": bool,
    "body": bool} for the DNA files it reads, and "head_written" for a head it writes (its mesh or its DNA)."""
    head_mesh = any(m.get(PROP_ROLE) == "head" for m in meshes)
    head_present = not opts.character or head_mesh
    has_head = bool(arm.get("mfb_head_dna"))
    curves = opts.animation and has_head and head_present
    body = bool(export_ue.body_dna_path(arm))
    return {"head": has_head and (opts.dna and head_present or curves),
            "body": body and (opts.dna or (opts.character and opts.skeleton == "BODY")
                              or (curves and bool(arm.get(rig.PROP_BODY_RIG)) and bool(arm.get(rig.PROP_BODY_DNA)))),
            "head_written": opts.character and head_mesh or opts.dna and has_head and head_present}


def _validate(kind, d, o):
    """Validate's RigLogic checks of `d`, and its MetaHuman Creator errors against its original `o` (or None), as
    ([(level, text)], [text]). A DNA without the layers they read is an error, as is one they can't get through."""
    if d.definition is None or d.behavior is None:
        gone = " and ".join(n for n, x in (("definition", d.definition), ("behaviour", d.behavior)) if x is None)
        return [(U.ERROR, f"{kind} DNA: no {gone} layer, which RigLogic needs")], []
    try:
        riglogic = [(m.level, f"{kind} DNA: {m.text}") for m in E.validate_riglogic(d)
                    if m.level in (U.ERROR, U.WARNING)]
    except Exception as exc:                # malformed data the reader let through
        return [(U.ERROR, f"{kind} DNA: malformed, Validate can't check it ({type(exc).__name__}: {exc})")], []
    if o is None:
        return riglogic, []
    try:
        return riglogic, [f"{kind}: {m.text}" for m in E.validate_against_reference(d, o) if m.level == U.ERROR]
    except Exception as exc:
        return riglogic, [f"{kind}: can't compare ({type(exc).__name__}: {exc})"]


def _joints_apart(head, body) -> str:
    """U.joints_apart of two DNAs, each in its own unit and axes."""
    def places(dna):
        d = dna.definition
        if len({len(x) for x in (d.joint_names, d.joint_parents, d.neutral_translations, d.neutral_rotations)}) > 1:
            raise ValueError(f"{dna.path.name} doesn't give every joint a parent and a place")
        at = joint_rest_matrices(dna, Space.for_dna(dna))[:, :3, 3] * 100
        if not np.isfinite(at).all():
            raise ValueError(f"{dna.path.name} has joints whose place isn't a number")
        return dict(zip(d.joint_names, at))
    try:
        return U.joints_apart(places(head), places(body))
    except Exception as exc:                # malformed (a hierarchy with a cycle, say): the line keeps the rest
        return f"Can't compare the joints the head and the body share ({type(exc).__name__}: {exc})"


def _dna(arm, meshes, dnas, opts) -> U.Line:
    reads = _reads(arm, meshes, opts)
    files = [(f"the {kind} DNA", path, kind) for kind, path in
             (("head", arm.get("mfb_head_dna")), ("body", export_ue.body_dna_path(arm))) if path and reads[kind]]
    # the DNA that names a mesh's morph targets: the one the export reads (export_ue.shape_dna_path), which for a
    # head or body mesh is the DNA in use, not the file the mesh was assembled from
    named: dict[str, list] = {}
    for m in meshes:
        path = export_ue.shape_dna_path(m, arm) if m.get(SHAPE_CHANNELS) else ""
        if path:
            named.setdefault(path, []).append(m.name)
    files += [(f"the DNA that names the morph targets of {U.names(objs, 1)}", path, None)
              for path, objs in named.items() if path not in {p for _, p, _ in files}]
    if not files:
        return U.dna([], [], [], [], needed=False)
    missing, unreadable, riglogic, reference, objects, uncompared = [], [], [], [], [], []
    valid = {}
    for what, path, kind in files:
        if not dnas.exists(path):
            missing.append(f"{what} ({Path(str(path)).name})")
        elif dnas.get(path, 1 if kind else 0) is None:
            unreadable.append(f"{what} ({Path(str(path)).name})")
        else:
            continue
        objects += named.get(str(path), [])
    for what, path, kind in files:
        d = dnas.get(path) if kind and dnas.exists(path) else None
        if d is None:
            continue
        original = arm.get(pose_ui.ORIGINAL_PROP.format(kind=kind))
        o = None
        if original and original != path:   # edited: compare with the DNA it was assembled from
            o = dnas.get(original) if dnas.exists(original) else None
            if o is None:
                why = "can't be read" if dnas.exists(original) else "is missing"
                uncompared.append(f"the {kind} DNA's original ({Path(str(original)).name}) {why}")
        rl, ref = _validate(kind, d, o)
        riglogic += rl
        reference += ref
        if not any(level == U.ERROR for level, _ in rl):
            valid[kind] = d
    # in Blender one skeleton holds both, but their DNA files go to Unreal as they are
    both = opts.dna if opts.dnas is None else {"head", "body"} <= set(opts.dnas)
    apart = _joints_apart(valid["head"], valid["body"]) if both and len(valid) == 2 else ""
    return U.dna(missing, unreadable, riglogic, reference, objects, uncompared, apart=apart)


def _animation(scene, arm, meshes, dnas, opts) -> U.Line:
    head_mesh = not opts.character or any(m.get(PROP_ROLE) == "head" for m in meshes)
    reason = ("Face Animation Curves is off" if not opts.animation else
              f"{arm.name} has no head" if not arm.get("mfb_head_dna") else
              "no head mesh in the character FBX" if not head_mesh else "")
    fs = opts.frame_start if opts.frame_start >= 0 else scene.frame_start
    fe = opts.frame_end if opts.frame_end >= 0 else scene.frame_end
    baked = rig.baked_message(arm) if rig.baked(arm) else export_ue.face_curves_problem(arm)
    keyed = None
    if not reason:
        raw = None
        if arm.get(rig.PROP_DRIVE, "BOARD") == "RAW":     # the raw controls the face rig reads
            d = dnas.get(rig.head_dna_path(arm), 0) if dnas.exists(rig.head_dna_path(arm)) else None
            raw = list(d.definition.raw_control_names) if d is not None and d.definition is not None else None
        keyed = face_keys(arm, raw)
    line = U.animation(reason, fs, fe, keyed, baked,
                       scene_range=opts.frame_start < 0 and opts.frame_end < 0)
    return U.body_animation(line, export_ue.body_animation_problem(arm), opts.body_animation)


def _lod(arm, meshes, dnas, opts) -> U.Line:
    head = arm.get("mfb_head_dna")
    if not head:
        return U.level_of_detail(None, 0, [])
    if not _reads(arm, meshes, opts)["head_written"]:     # clothes only, say: no head to show the shapes on
        return U.level_of_detail(0, 0, [], written=False)
    lod = game_lod.game_lod(arm)
    if lod == 0:
        return U.level_of_detail(0, 0, [])
    d = dnas.get(head, 2) if dnas.exists(head) else None
    if d is None:
        return U.level_of_detail(lod, 0, [], unknown="the head DNA can't be read")
    lod = min(lod, d.descriptor.lod_count - 1)
    original = arm.get(pose_ui.ORIGINAL_PROP.format(kind="head"))
    if not original or original == head:
        return U.level_of_detail(lod, 0, [])
    o = dnas.get(original, 2) if dnas.exists(original) else None
    if o is None:
        return U.level_of_detail(lod, 0, [], unknown="the DNA it was assembled from can't be read")
    meshes = d.definition.lod_meshes
    changed = U.edited_channels(d, o, meshes.for_lod(0)) & set(X.lod_channels(d, 0).tolist())
    # the game LOD shows the edit where it has the channel, with the edit carried to its own meshes' targets
    shown = set(X.lod_channels(d, lod).tolist()) & U.edited_channels(d, o, meshes.for_lod(lod))
    hidden = sorted(changed - shown)
    channel_names = d.definition.blend_shape_channel_names
    return U.level_of_detail(lod, len(changed), [channel_names[c] if c < len(channel_names) else str(c)
                                                 for c in hidden])


def run(context, arm, opts: Options | None = None) -> list[U.Line]:
    """One line per check, for the export of `arm` with these settings."""
    opts = opts or Options()
    if arm is None:
        return [U.no_character()]
    for o in bpy.data.objects:              # what Edit Mode holds, not what the mesh had when it was entered
        if o.type == "MESH" and o.mode == "EDIT":
            o.update_from_editmode()
    dnas = _DNAs()
    meshes, skipped = export_ue.export_meshes(arm, context.scene, opts.selected) if opts.character else ([], [])
    scene = context.scene
    checks = (("CHARACTERS", lambda: _characters(context, arm, opts)), ("SKELETONS", lambda: _skeletons(arm)),
              ("CLOTHES", lambda: _clothes(scene, arm, meshes, skipped, opts)),
              ("MESHES", lambda: _meshes(arm, meshes, dnas, opts)), ("DNA", lambda: _dna(arm, meshes, dnas, opts)),
              ("ANIMATION", lambda: _animation(scene, arm, meshes, dnas, opts)),
              ("LOD", lambda: _lod(arm, meshes, dnas, opts)))
    lines = []
    for cid, run_check in checks:
        try:
            lines.append(run_check())
        except Exception as exc:            # one check that can't run (a malformed file) leaves the others
            lines.append(U.not_checked(cid, f"{type(exc).__name__}: {exc}"))
    return lines


def store(context, arm, lines, at_export: bool, skeleton: str = "FULL") -> None:
    """Keep the result for the panel, until the next check, with the skeleton it was for (what Select shows)."""
    st = context.scene.mfb_unreal_check
    st.lines.clear()
    for ln in lines:
        item = st.lines.add()
        item.check, item.level, item.text = ln.check, ln.level, ln.text
        item.vertices, item.fix, item.fix_arg = ln.vertices, ln.fix, ln.fix_arg
        for n in ln.objects:
            item.objects.add().name = n
    st.checked = arm
    st.at_export = at_export
    st.skeleton = skeleton


def check(context) -> list[U.Line]:
    """The panel's Check: the character the export would take, with the export's default settings."""
    arm, chosen = panel_rig(context)
    lines = run(context, arm, Options(chosen=chosen))
    store(context, arm, lines, False)
    return lines


def at_export(op, context, arm, selected, dnas=None) -> str:
    """Export to Unreal's own check, with its settings: kept for the panel; what to report, "" when all is fine.
    dnas: the DNA files it wrote ("head", "body"), None when the caller doesn't say.
    The check never stops the export, nor breaks it."""
    named = bool(op.armature) and bpy.data.objects.get(op.armature) is arm
    by_selection = selected is not None and op.character and any(export_ue._rigs_of(o) for o in selected)
    opts = Options(character=op.character, animation=op.animation, dna=getattr(op, "dna", True),
                   skeleton=getattr(op, "skeleton", "FULL"), selected=selected,
                   frame_start=op.frame_start, frame_end=op.frame_end,
                   body_animation=bool(getattr(op, "body_animation", False)),
                   chosen=named or by_selection or picked(context) is arm, dnas=dnas)
    try:
        lines = run(context, arm, opts)
        store(context, arm, lines, True, opts.skeleton)
    except Exception as exc:
        return f"Ready for Unreal Check couldn't run ({type(exc).__name__}: {exc})"
    found = U.summary(lines)
    return f"Ready for Unreal Check: {found}. The Export to Unreal panel lists them" if found else ""


# --------------------------------------------------------------------------- properties and operators


def _rig_poll(self, obj) -> bool:
    """The assembled rigs of the scene Character is on."""
    return export_ue.is_character_rig(obj) and in_scene(obj, self.id_data)


class MFB_CheckObject(bpy.types.PropertyGroup):
    pass                                    # its name: an object a line is about


class MFB_CheckLine(bpy.types.PropertyGroup):
    check: StringProperty()
    level: StringProperty()
    text: StringProperty()
    objects: CollectionProperty(type=MFB_CheckObject)
    vertices: BoolProperty()
    fix: StringProperty()
    fix_arg: StringProperty()


class MFB_UnrealCheck(bpy.types.PropertyGroup):
    armature: PointerProperty(
        type=bpy.types.Object, name="Character", poll=_rig_poll,
        description="The character Export to Unreal and Check take, one of this scene's. With Selected Meshes "
                    "Only, the one the selected meshes belong to comes first. Empty: the scene's first assembled "
                    "rig, by name")
    lines: CollectionProperty(type=MFB_CheckLine)
    checked: PointerProperty(type=bpy.types.Object)      # the rig the lines are about
    at_export: BoolProperty()                            # the lines are from the last export, with its settings
    skeleton: StringProperty(default="FULL")             # the export's skeleton: the weights Select looks at


def _line(context, index):
    st = context.scene.mfb_unreal_check
    return st.lines[index] if 0 <= index < len(st.lines) else None


class MFB_OT_unreal_check(bpy.types.Operator):
    """Find what would go wrong in Unreal before you export: the export's default settings (every mesh, the scene's
    frames), for the character Export to Unreal takes"""
    bl_idname = "mfb.unreal_check"
    bl_label = "Check"
    bl_options = {"REGISTER"}

    def execute(self, context):
        try:
            found = U.summary(check(context))
        except Exception as exc:
            self.report({"ERROR"}, f"Ready for Unreal Check couldn't run ({type(exc).__name__}: {exc})")
            return {"CANCELLED"}
        self.report({"WARNING"} if found else {"INFO"}, f"Ready for Unreal Check: {found or 'no problems found'}")
        return {"FINISHED"}


class MFB_OT_unreal_check_select(bpy.types.Operator):
    """Select what this line is about: the meshes, or in Edit Mode the vertices that won't follow the rig"""
    bl_idname = "mfb.unreal_check_select"
    bl_label = "Select"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        from .ctx import set_mode
        line = _line(context, self.index)
        if line is None:
            return {"CANCELLED"}
        layer = context.view_layer
        objs = [o for o in (bpy.data.objects.get(i.name) for i in line.objects) if o is not None]
        # only what can be selected here: in this view layer, shown, selectable, not linked from another file
        shown = [o for o in objs if o.name in layer.objects and o.visible_get(view_layer=layer) and not o.hide_select
                 and o.library is None]
        hidden = sorted({i.name for i in line.objects} - {o.name for o in shown})
        if not shown:
            self.report({"WARNING"}, f"Nothing to select: hidden or gone ({U.names(hidden)})")
            return {"CANCELLED"}
        arm = context.scene.mfb_unreal_check.checked
        # the vertices that won't follow the rig, of the meshes the export writes (a mesh it leaves out is selected
        # as an object, when no vertex is to be shown)
        written = set(export_ue.export_meshes(arm, context.scene)[0]) if line.vertices and arm else set()
        bones = kept_bones(arm, context.scene.mfb_unreal_check.skeleton) if written else None
        masks = {o: unweighted(o, arm, bones=bones) for o in shown if o in written and o.data.library is None}
        edit = [o for o, mask in masks.items() if mask.any()]
        if context.mode != "OBJECT" and layer.objects.active is not None:
            set_mode(layer.objects.active, "OBJECT")
        for o in layer.objects:
            if o.select_get(view_layer=layer):
                o.select_set(False, view_layer=layer)
        for o in edit or shown:
            o.select_set(True, view_layer=layer)
        layer.objects.active = (edit or shown)[0]
        if edit:
            import bmesh
            set_mode(edit[0], "EDIT")
            context.tool_settings.mesh_select_mode = (True, False, False)
            edit = [o for o in edit if o.mode == "EDIT"]
            for o in edit:
                bm = bmesh.from_edit_mesh(o.data)
                bm.verts.index_update()             # the mesh's vertex order, which the mask follows
                mask = masks[o]
                for f in bm.faces:
                    f.select = False
                for e in bm.edges:
                    e.select = False
                for v in bm.verts:
                    v.select = v.index < len(mask) and bool(mask[v.index])
                bm.select_flush(True)               # edges and faces whose vertices are all selected
                bmesh.update_edit_mesh(o.data)
        count = sum(int(masks[o].sum()) for o in edit)
        what = f"{count} {'vertex' if count == 1 else 'vertices'} of {U.names([o.name for o in edit])}" if edit \
            else U.names([o.name for o in shown])
        apart = sorted({o.name for o in shown} - {o.name for o in edit}) if edit else []
        self.report({"INFO"}, f"Selected {what}" + (f"; not in Edit Mode: {U.names(apart)}" if apart else "")
                    + (f"; hidden or gone: {U.names(hidden)}" if hidden else ""))
        return {"FINISHED"}


class MFB_OT_unreal_check_fix(bpy.types.Operator):
    """Fix what this line found"""
    bl_idname = "mfb.unreal_check_fix"
    bl_label = "Fix"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        line = _line(context, properties.index)
        if line is None:
            return cls.__doc__
        if line.fix == "PICK":
            return f"Pick {line.fix_arg}, the active object's character, in Character"
        if line.fix == "COMBINE":
            return ("Turn on Combine Skeletons in the Character Assembler. The character keeps its two skeletons until "
                    "you assemble it again")
        if line.fix == "RANGE":
            return f"Set the scene's frame range to the face keys, {line.fix_arg.replace(',', '-')}"
        return cls.__doc__

    def execute(self, context):
        line = _line(context, self.index)
        if line is None or not line.fix:
            return {"CANCELLED"}
        scene = context.scene
        if line.fix == "PICK":
            arm = bpy.data.objects.get(line.fix_arg)
            if arm is None or not export_ue.is_character_rig(arm):
                self.report({"ERROR"}, f"{line.fix_arg} is no longer an assembled rig: check again")
                return {"CANCELLED"}
            scene.mfb_unreal_check.armature = arm
            done = f"Character: {arm.name}"
        elif line.fix == "COMBINE":
            scene.mfb_assembler.combine_skeletons = True
            done = "Combine Skeletons is on in the Character Assembler: assemble the character again"
        elif line.fix == "RANGE":
            first, last = (int(v) for v in line.fix_arg.split(","))
            scene.frame_start = first
            scene.frame_end = last
            done = f"Frame range {first}-{last}"
        else:
            return {"CANCELLED"}
        check(context)
        self.report({"INFO"}, done)
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel


_ICONS = {U.ERROR: "CANCEL", U.WARNING: "ERROR", U.OK: "CHECKMARK"}


def _chars(context) -> int:
    """About how many characters of text fit across the panel."""
    width = context.region.width if context.region is not None else 300
    scale = context.preferences.system.ui_scale or 1.0         # 0 without a window
    return max(24, int(width / (7 * scale)))


def draw(layout, context) -> None:
    """Check, and the last result."""
    st = context.scene.mfb_unreal_check
    layout.operator("mfb.unreal_check", icon="VIEWZOOM")
    if not st.lines:
        return
    box = layout.box()
    found = U.summary([U.Line(ln.check, ln.level, ln.text) for ln in st.lines])
    who = st.checked.name if st.checked is not None else "nothing to export"
    box.label(text=f"{'At export' if st.at_export else 'Checked'}: {who}")
    box.label(text=found.split(" (")[0] if found else "Ready for Unreal")
    width = _chars(context)
    for i, ln in enumerate(st.lines):
        col = box.column(align=True)
        row = col.row(align=True)
        row.alert = ln.level == U.ERROR
        title = U.TITLES.get(ln.check, ln.check)
        if ln.level == U.OK:
            row.label(text=f"{title}: {ln.text}", icon=_ICONS[U.OK])
            continue
        row.label(text=title, icon=_ICONS.get(ln.level, "INFO"))
        if len(ln.objects):
            row.operator("mfb.unreal_check_select", text="Select").index = i
        if ln.fix:
            row.operator("mfb.unreal_check_fix", text="Fix").index = i
        for part in textwrap.wrap(ln.text, width):
            col.label(text=part)


CLASSES = (MFB_CheckObject, MFB_CheckLine, MFB_UnrealCheck, MFB_OT_unreal_check, MFB_OT_unreal_check_select,
           MFB_OT_unreal_check_fix)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_unreal_check = PointerProperty(type=MFB_UnrealCheck)


def unregister():
    del bpy.types.Scene.mfb_unreal_check
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

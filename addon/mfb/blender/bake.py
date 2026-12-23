"""Bake Rig Animation: key what a character's rigs write on every frame, so the face and body corrections play and
render from keys, with no handler running.

On each frame of the range, the bake sets the frame, runs the character's rigs (rig.update_rig) and reads back what
they wrote: the location, Euler rotation and scale of every bone RigLogic drives (body and face; the rigs write
Euler rotation whatever the bone's rotation mode, rig.pose_transforms), the shape-key values of each face mesh, and
the wrinkle values (wm_*) of each face mesh object. Nothing in the file changes until every frame is read: the keys
then go into actions of their own, one per animated datablock (the armature, each set of shape keys, each face mesh
object), each played by an NLA track named "MFB Bake" on that datablock. The user's actions (the face board's, the
body's, the raw attributes') are never touched. An action the bake made carries PROP_BAKE, an ID pointer to the
armature it was baked for; a new bake, or Un-bake, removes those strips and actions, and only those.

An NLA track plays under the datablock's own action, and not at all with the datablock's NLA off or another track
soloed: the bake refuses those cases (Refused, after the first frame read, before anything changes) rather than make
keys that wouldn't play.
"""
from __future__ import annotations

import time
from contextlib import ExitStack

import bpy
import numpy as np
from bpy.props import IntProperty, StringProperty

from . import meshio as MIO
from . import game_lod, rig

PROP_BAKE = rig.PROP_BAKE   # armature: {"start", "end", "strips"} of its bake; its rigs don't run meanwhile
TRACK = "MFB Bake"          # the NLA track (and strip) playing a bake action
SAME = 1e-7                 # a channel whose values stay within this is keyed once
STEP_SECONDS = 0.1          # frames read per timer tick of the modal bake, at most this long


_running = None                     # the bake in progress (modal), if any: one at a time


class Written(Exception):
    """The bake is written and stands, but what came after it failed."""


class Refused(Exception):
    """The bake can't make keys that play as the rig does; nothing was changed."""


def baked(arm) -> tuple[int, int] | None:
    """The frame range of the armature's bake, or None."""
    info = arm.get(PROP_BAKE)
    return (int(info["start"]), int(info["end"])) if info else None


def in_scene(arm, scene) -> bool:
    return scene.objects.get(arm.name) == arm


def problem(arm, scene) -> str:
    """Why the armature's rigs can't be baked in this scene now, or ""."""
    if arm is None or arm.type != "ARMATURE" or not arm.get(rig.PROP_RIG):
        return "Pick an assembled character"
    if not in_scene(arm, scene):
        return f"{arm.name} isn't in the scene {scene.name}: bake it from its own scene, whose frames it plays"
    if arm.get(rig.PROP_EDITING):
        return f"Finish editing the pose in the Pose Editor first: it holds the {arm[rig.PROP_EDITING]} rig still"
    if game_lod.previewing(arm):
        return (f"End the Game LOD preview first ({game_lod.panel(arm)}): the bake keys what the rig gives at the "
                "character's own LOD")
    return ""


# --------------------------------------------------------------------------- what the rigs write


def targets(arm) -> dict:
    """What the character's rigs write, after a run (rig.update_rig): the pose bone indices they drive, each set of
    shape keys of the face meshes with the face rig's mesh, and the face mesh objects with wrinkle values and the
    wrinkle property names. A garment's shape keys count for the clothing correctives the body rig plays, and the
    armature for the face attributes extra bones are driven by. Only rigs that ran count."""
    bones, keys, maps = set(), {}, {}
    for kind in ("body", "head"):
        rt = rig.cached_runtime(arm, kind)
        if rt is None or rt.last_key is None:
            continue
        bones |= rig.driven_bones(rt)
        if kind == "body":
            for obj in rig.corrected_meshes(arm):
                if obj.data.shape_keys not in keys and _key_blocks(obj.data.shape_keys, obj):
                    keys[obj.data.shape_keys] = obj
        if kind == "head":
            for obj in rig.face_meshes(arm):
                key = obj.data.shape_keys
                if key is not None and key not in keys:
                    keys[key] = obj
                if obj.get("mfb_wrinkles"):
                    maps[obj] = [f"wm_{a}" for a in rt.map_attrs]
    attrs = _drive_attrs(arm)
    if attrs:
        maps[arm] = attrs
    return {"bones": sorted(bones), "keys": keys, "maps": maps}


def _drive_attrs(arm) -> list[str]:
    """The face root's raw attributes that extra bones are driven by, when the face rig writes them (Face Board): it
    doesn't while a bake plays. In Raw Attributes mode they are the user's own keys, and play on."""
    from . import extra_bones
    rt = rig.cached_runtime(arm, "head")
    if rt is None or rt.last_key is None or arm.get(rig.PROP_DRIVE, "BOARD") == "RAW":
        return []
    return sorted({attr for _bone, _axis, attr, _deg in extra_bones.drives(arm)})


def _key_blocks(key, obj) -> list:
    """The shape keys of `obj` the rig gives a value: all but the reference key, whose value does nothing; on a
    garment, its clothing correctives."""
    names = set(obj[rig.PROP_CORRECTIVES]) if rig.PROP_BOUND in obj and obj.get(rig.PROP_CORRECTIVES) else None
    return [kb for kb in key.key_blocks if kb != key.reference_key and (names is None or kb.name in names)]


def read(arm, what: dict) -> tuple[np.ndarray, dict, dict]:
    """What the rigs wrote, now: bone rows (location, Euler rotation, scale), shape-key values per set, wrinkle values
    per object."""
    pbs = arm.pose.bones
    out = [MIO.read(pbs, prop, 3) for prop in ("location", "rotation_euler", "scale")]
    bones = np.concatenate(out, axis=1)[what["bones"]]
    keys = {}
    for key, obj in what["keys"].items():
        written = {kb.name for kb in _key_blocks(key, obj)}
        keys[key] = MIO.key_values(key)[[i for i, kb in enumerate(key.key_blocks) if kb.name in written]]
    maps = {}
    for obj, attrs in what["maps"].items():
        holder = pbs[rig.FACE_ROOT] if obj == arm else obj
        maps[obj] = np.float32([float(holder.get(a, 0.0)) for a in attrs])
    return bones, keys, maps


# --------------------------------------------------------------------------- the user's state


_TRANSFORM = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


def _floats(holder) -> dict:
    return {k: holder[k] for k in holder.keys()
            if isinstance(holder[k], (int, float)) and not isinstance(holder[k], bool)}


def _inputs(arm) -> list:
    """The objects whose state the rigs read: the armature (driver bones, raw attributes), the face board, the eye
    aim controls of boards made before the board had them, and the Body Animation Controls."""
    from . import body_controls
    board = bpy.data.objects.get(arm.get(rig.PROP_BOARD_NAME, ""))
    aim = bpy.data.objects.get(arm.get(rig.PROP_AIM_NAME, ""))
    objs = [arm, board, aim, *(aim.children if aim is not None else ()), body_controls.controls_of(arm)]
    return list(dict.fromkeys(o for o in objs if o is not None))


def _meshes(arm) -> list:
    return list(dict.fromkeys([*(o for o in arm.children if o.type == "MESH"), *rig.corrected_meshes(arm)]))


def _owned(arm) -> list:
    """The character's datablocks a bake animates: the armature, the meshes parented to it (and garments with
    clothing correctives, parented or not) and their shape keys."""
    meshes = _meshes(arm)
    keys = [o.data.shape_keys for o in meshes if o.data.shape_keys is not None]
    return [arm, *meshes, *dict.fromkeys(keys)]


def snapshot(arm, scene) -> dict:
    """The frame, and the character as it is: what its rigs read (setting frames for the bake changes the animated
    values, and unkeyed edits would be lost) and what they last wrote (bones, shape-key values, wrinkle values, even
    edited by hand since), with the input each rig last ran with."""
    objs = []
    # every character's controls in the scene: a bake sets frames for the whole scene, and an unkeyed edit of another
    # character's animated knob would be lost too
    others = [o for o in scene.objects if o != arm and o.type == "ARMATURE" and o.get(rig.PROP_RIG)]
    for obj in dict.fromkeys(o for a in (arm, *others) for o in _inputs(a)):
        rec = {"obj": obj, "props": _floats(obj), "transform": [tuple(getattr(obj, p)) for p in _TRANSFORM]}
        if obj.pose is not None:
            rec["bones"] = [(pb.name, [tuple(getattr(pb, p)) for p in _TRANSFORM], _floats(pb))
                            for pb in obj.pose.bones]
        objs.append(rec)
    meshes = _meshes(arm)
    keys = {}
    for o in meshes:
        key = o.data.shape_keys
        if key is not None and key not in keys:
            keys[key] = MIO.key_values(key)
    wrinkles = {o: {k: o[k] for k in o.keys() if k.startswith("wm_")} for o in meshes}
    runs = {}
    for kind in ("body", "head"):
        rt = rig.cached_runtime(arm, kind)
        if rt is not None:           # the runtime itself: sampling at another (animated) LOD builds another one
            written = None if rt.written is None else (rt.written[0].copy(), rt.written[1].copy())
            runs[kind] = (rt, rt.last_key, written)
    maps = arm.get(rig.PROP_MAPS)
    return {"frame": scene.frame_current, "subframe": scene.frame_subframe, "objects": objs, "keys": keys,
            "wrinkles": wrinkles, "runs": runs, "maps": maps.to_dict() if maps is not None else None}


def restore(arm, scene, saved: dict, shown: dict | None = None) -> None:
    """Back to the saved frame and the character as it was. Its rigs are told they last ran with the saved inputs (and
    wrote what they had written), so they don't run again until those change; other characters' rigs aren't run.
    `shown`: what a bake just written animates (targets()): the character plays it now, so the frame shows the new
    keys there (bones, shape keys, wrinkle values), and only the rest is put back, the controls included."""
    driven = {arm.pose.bones[i].name for i in shown["bones"]} if shown else set()
    animated = shown["keys"] if shown else {}
    with_maps = shown["maps"] if shown else {}
    keyed = ("location", "rotation_euler", "scale")         # what the bake keys on a driven bone
    with rig.handlers_paused():
        scene.frame_set(saved["frame"], subframe=saved["subframe"])
        for rec in saved["objects"]:
            obj = rec["obj"]
            for p, v in zip(_TRANSFORM, rec["transform"]):
                setattr(obj, p, v)
            for k, v in rec["props"].items():
                obj[k] = v
            for name, values, props in rec.get("bones", ()):
                pb = obj.pose.bones.get(name)
                if pb is None:
                    continue
                for p, v in zip(_TRANSFORM, values):
                    if obj != arm or name not in driven or p not in keyed:
                        setattr(pb, p, v)
                played = with_maps.get(arm, ()) if obj == arm and name == rig.FACE_ROOT else ()
                for k, v in props.items():
                    if k not in played:
                        pb[k] = v
        for key, v in saved["keys"].items():
            if key not in animated and len(key.key_blocks) == len(v):
                MIO.set_key_values(key, v)
                key.user.update_tag()
        for obj, values in saved["wrinkles"].items():
            mapped = set(with_maps.get(obj, ()))           # the wrinkle values the new bake keys on it
            for k in [k for k in obj.keys() if k.startswith("wm_") and k not in values and k not in mapped]:
                del obj[k]
            for k, v in values.items():
                if k not in mapped:
                    obj[k] = v
            obj.update_tag()
        for kind, (rt, last, written) in saved["runs"].items():
            rig._runtimes[(rig.owner_key(arm), kind)] = rt
            rt.last_key, rt.written = last, written
        if saved["maps"] is not None:
            arm[rig.PROP_MAPS] = saved["maps"]
        elif rig.PROP_MAPS in arm:
            del arm[rig.PROP_MAPS]
        arm.update_tag()


# --------------------------------------------------------------------------- actions


def _escape(name: str) -> str:
    return bpy.utils.escape_identifier(name)


def _plan(arm, what: dict) -> list:
    """(datablock, action name, rows) for each datablock the bake animates; a row is (data path, index, group, a
    function picking its values from the frames read)."""
    pbs = arm.pose.bones
    plan = []
    rows = []
    for col, i in enumerate(what["bones"]):
        name = _escape(pbs[i].name)
        for p, prop in enumerate(("location", "rotation_euler", "scale")):
            for axis in range(3):
                rows.append((f'pose.bones["{name}"].{prop}', axis, pbs[i].name,
                             lambda r, c=col, k=3 * p + axis: r["bones"][:, c, k]))
    for j, a in enumerate(what["maps"].get(arm, ())):
        rows.append((f'pose.bones["{rig.FACE_ROOT}"]["{_escape(a)}"]', 0, rig.FACE_ROOT,
                     lambda r, j=j: r["maps"][arm][:, j]))
    if rows:
        plan.append((arm, f"MFB_bake_{arm.name}", rows))
    for key, obj in what["keys"].items():
        rows = [(f'key_blocks["{_escape(kb.name)}"].value', 0, "", lambda r, k=key, j=j: r["keys"][k][:, j])
                for j, kb in enumerate(_key_blocks(key, obj))]
        if rows:
            plan.append((key, f"MFB_bake_{arm.name}_{obj.name}_shapes", rows))
    for obj, attrs in what["maps"].items():
        if obj == arm:
            continue                                    # with the bones
        rows = [(f'["{_escape(a)}"]', 0, "Wrinkles", lambda r, o=obj, j=j: r["maps"][o][:, j])
                for j, a in enumerate(attrs)]
        if rows:
            plan.append((obj, f"MFB_bake_{arm.name}_{obj.name}_wrinkles", rows))
    return plan


def _active_paths(idb) -> set:
    """(data path, index) of each channel the datablock's own action keys."""
    ad = idb.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    return {(fc.data_path, fc.array_index) for fc in fcurves or ()}


def check_playable(arm, what: dict) -> None:
    """Raise Refused when keys on an NLA track wouldn't play what the rigs write: a datablock's NLA is off, in tweak
    mode or has another track soloed, or its own action keys channels the rigs write (it plays over NLA tracks)."""
    for key in what["keys"]:
        others = sorted({o.parent.name for o in bpy.data.objects if o.data == key.user and o.parent is not None
                         and o.parent != arm and o.parent.get(rig.PROP_RIG)})
        if others:
            raise Refused(f"The shape keys of {key.user.name} are shared with {', '.join(others)}: one set of keys "
                          f"can't play two faces. Make the mesh single-user (Object > Relations > Make Single User > "
                          f"Object & Data), then bake again")
    for idb, _, rows in _plan(arm, what):
        ad = idb.animation_data
        if ad is None:
            continue
        label = f"{idb.name} ({'shape keys of ' + idb.user.name if idb.id_type == 'KEY' else idb.id_type.lower()})"
        if ad.use_tweak_mode:
            raise Refused(f"{label} is in NLA tweak mode: leave it (Tab in the NLA editor), then bake again")
        if not ad.use_nla:
            raise Refused(f"{label} has its NLA turned off, so a bake track wouldn't play: turn it on in the NLA "
                          f"editor, then bake again")
        solo = [t.name for t in ad.nla_tracks if t.is_solo]
        if solo:
            raise Refused(f"{label} plays only its soloed NLA track {solo[0]}: un-solo it, then bake again")
        driven = {(fc.data_path, fc.array_index) for fc in ad.drivers if not fc.mute}
        by_driver = [path for path, index, _, _ in rows if (path, index) in driven]
        if by_driver:
            raise Refused(f"{label} has a driver on {by_driver[0]}, a channel the rig writes: a driver plays over "
                          f"keys, so the bake couldn't show the rig there. Remove or mute the driver, then bake again")
        own = _active_paths(idb)
        clash = [path for path, index, _, _ in rows if (path, index) in own]
        if clash:
            raise Refused(f"{label}'s own action {ad.action.name} keys {len(clash)} channels the rig writes, such as "
                          f"{clash[0]}: an action plays over NLA tracks, so the bake couldn't show the rig there. "
                          f"Remove those channels from the action, then bake again")


def _new_action(name: str, idb, arm, made: list):
    """An empty action for a datablock, marked as the armature's bake (and added to `made` at once, so a failure
    after it removes it); and its slot and the collection to add its F-curves to. Blender 4.4 and later keep F-curves
    in a slot's channel bag; earlier, in the action."""
    act = bpy.data.actions.new(name)
    made.append(("action", act))
    act[PROP_BAKE] = arm
    if hasattr(act, "slots"):
        slot = act.slots.new(id_type=idb.id_type, name=idb.name)
        strip = act.layers.new("Bake").strips.new(type="KEYFRAME")
        return act, slot, strip.channelbag(slot, ensure=True).fcurves
    return act, None, act.fcurves


def _new_fcurve(fcurves, path: str, index: int, group: str):
    for kwargs in ({"group_name": group}, {"action_group": group}, {}):
        try:
            return fcurves.new(path, index=index, **kwargs)
        except TypeError:
            continue
    raise TypeError(f"can't make an F-curve for {path}")


_LINEAR = None


def _put(fc, frames: np.ndarray, values: np.ndarray) -> None:
    """Key the values on the frames, linear in between; a channel that doesn't change gets one key."""
    global _LINEAR
    if _LINEAR is None:
        _LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    if len(values) and float(values.max() - values.min()) <= SAME:
        frames, values = frames[:1], values[:1]
    n = len(frames)
    pts = fc.keyframe_points
    pts.add(n)
    co = np.empty(2 * n, np.float32)
    co[0::2], co[1::2] = frames, values
    pts.foreach_set("co", co)
    pts.foreach_set("interpolation", [_LINEAR] * n)
    fc.update()


def _strip(track, act, slot, start: int):
    strip = track.strips.new(TRACK, start, act)
    if slot is not None and getattr(strip, "action_slot", slot) != slot:
        strip.action_slot = slot
    return strip


def _play(idb, act, slot, start: int, end: int, made: list):
    """Play the action on the datablock from an NLA track of its own, above its other tracks (added to `made` as soon
    as it exists). Returns the track and its strip."""
    act.use_frame_range = True
    act.frame_start, act.frame_end = start, max(end, start + 1)
    ad = idb.animation_data or idb.animation_data_create()
    track = ad.nla_tracks.new()
    made.append(("track", (idb, track)))
    track.name = TRACK
    return track, _strip(track, act, slot, start)


def _bake_strips(arm) -> list:
    """(datablock, NLA track, strip) of each strip the armature's bake made, as it recorded them (arm[PROP_BAKE]
    ["strips"]: the datablock, the action made for it, and the track and strip names it gave): on one of the
    character's datablocks, the strip with the recorded names playing that action. NLA strips carry no identity of
    their own, so one the user renamed can't be told from a copy of theirs (repeated, then the bake's deleted, say):
    when the action plays there from no strip so named, raises Refused rather than guess, and nothing is removed. A
    copy of the character (Shift+D) plays copies of the actions and keeps them."""
    info = arm.get(PROP_BAKE)
    owned = _owned(arm)
    found = []
    for rec in (info.get("strips", []) if info else []):
        idb, act = rec.get("id"), rec.get("action")
        if idb is None or act is None or idb.animation_data is None:
            continue
        playing = [(t, st) for t in idb.animation_data.nla_tracks for st in t.strips if st.action == act]
        if not playing or not _ours(arm, owned, idb, act, rec):
            continue
        ours = [(t, st) for t, st in playing if t.name == rec.get("track") and st.name == rec.get("strip")]
        if len(ours) == 1:
            found.append((idb, *ours[0]))
        elif playing:
            where = ", ".join(f"{t.name} / {st.name}" for t, st in playing)
            raise Refused(f"{act.name} plays on {idb.name} from {where}, and no strip is the one the bake made "
                          f"({rec.get('track')} / {rec.get('strip')}): give the bake's track and strip back those "
                          f"names, or delete the strips you don't want, then try again")
    return found


def _ours(arm, owned: list, idb, act, rec) -> bool:
    """Whether a strip the bake recorded is this armature's to remove. A copy of the character (Shift+D, Alt+D, or the
    armature alone) keeps the original's record, pointing at the original's meshes and shape keys where they weren't
    copied, and the actions it didn't copy, marked with the armature they were baked for (act[PROP_BAKE]). So:
    - on a datablock of the character's (`owned`), or one the action was baked for this armature (a mesh moved out of
      the character since), with no other record naming the very same strip (datablock, action, track and strip
      names), it is this bake's;
    - on a datablock that isn't the character's, with an action baked for another armature, it is a reference the
      copy inherited: left alone, whether or not the original is still baked;
    - named by other records too: the action's mark decides, else the one character that has the datablock; if both
      or neither have it, raises Refused rather than guess."""
    mark = act.get(PROP_BAKE)
    same = ("action", "track", "strip")
    others = [o for o in bpy.data.objects if o != arm and o.type == "ARMATURE" and o.get(PROP_BAKE)
              and any(r.get("id") == idb and all(r.get(k) == rec.get(k) for k in same)
                      for r in o[PROP_BAKE].get("strips", []))]
    if not others:
        return idb in owned or mark == arm
    if mark == arm:
        return True
    if mark in others:
        return False
    mine, theirs = idb in owned, [o for o in others if idb in _owned(o)]
    if mine and not theirs:
        return True
    if theirs and not mine and len(theirs) == 1:
        return False
    raise Refused(f"{idb.name}'s baked strip is in the bake of {arm.name} and of "
                  f"{', '.join(o.name for o in others)}: parent the mesh to the character it belongs to, or Un-bake "
                  f"the other first")


def _drop(arm, strips: list, keep_record: bool = False) -> int:
    """Remove the armature's bake record (unless keep_record: a new bake's, already in place) and the given bake
    strips, a track once it holds nothing else, and actions baked for the armature that nothing uses any more (a
    strip or object of the user's that plays one keeps it). Returns how many actions went."""
    acts = {strip.action for _, _, strip in strips}
    for idb, track, strip in strips:
        _remove_strip(idb, track, strip)
    if PROP_BAKE in arm and not keep_record:    # the record points at the actions: a user of each until it goes
        del arm[PROP_BAKE]
    gone = 0
    for act in acts | {a for a in bpy.data.actions if a.get(PROP_BAKE) == arm}:
        if act.users == 0:
            bpy.data.actions.remove(act)
            gone += 1
    return gone


def _remove_strip(idb, track, strip) -> None:
    """Remove a bake strip, and its track once that holds nothing else."""
    track.strips.remove(strip)
    if not len(track.strips):
        idb.animation_data.nla_tracks.remove(track)


def remove(arm) -> int:
    """Remove the armature's bake. Returns how many actions went. Its strips are muted and its record goes first, so
    the rigs run again even if removing them fails part way: then raises Written (what is left is muted)."""
    strips = _bake_strips(arm)
    muted = []
    try:
        for _, _, strip in strips:
            was = strip.mute
            strip.mute = True
            muted.append((strip, was))      # only those muted: they are put back
        if PROP_BAKE in arm:
            del arm[PROP_BAKE]
    except BaseException:
        _undo(lambda: None, [(lambda st=st, m=m: setattr(st, "mute", m)) for st, m in reversed(muted)])
        raise
    try:
        return _drop(arm, strips)
    except Exception as exc:
        raise Written(f"un-baked, but the bake couldn't all be removed ({exc}): what is left of it is muted and plays "
                      f"nothing") from exc


def write(arm, what: dict, frames: np.ndarray, bones: np.ndarray, keys: dict, maps: dict) -> str:
    """Make the new bake's actions and tracks and record them as the bake, then remove the old bake. The old bake
    steps aside first: its strips muted, its tracks and actions renamed, so the new ones take their names at once.
    If anything fails before the new bake is recorded, what was made goes and the old bake is as it was, its record
    included. Once it is recorded, the new bake stands: if the old one can't all be removed, returns why (what is left
    of it stays muted), else ""."""
    check_playable(arm, what)
    old = _bake_strips(arm)
    start, end = int(frames[0]), int(frames[-1])
    read_ = {"bones": bones, "keys": keys, "maps": maps}
    made = []                       # ("action", action) / ("track", (datablock, track)), as each is made
    new = []                        # (action, its name, datablock, track, strip)
    aside = []                      # (old track or action, its name), as each is renamed
    muted = []                      # (old strip, its mute), as each is muted
    before = arm.get(PROP_BAKE)
    before = before.to_dict() if before is not None else None
    try:
        # and the actions baked for the armature that nothing plays any more (left by an Un-bake): they go below
        stale = [a for a in bpy.data.actions if a.get(PROP_BAKE) == arm and a.users == 0]
        for _, _, strip in old:
            was = strip.mute
            strip.mute = True
            muted.append((strip, was))
        for thing in dict.fromkeys([t for _, t, _ in old] + [st.action for _, _, st in old if st.action is not None]
                                   + stale):
            was = thing.name
            thing.name = f"{was} (old)"
            aside.append((thing, was))      # only those renamed: they get their name back
        for idb, name, rows in _plan(arm, what):
            act, slot, fcurves = _new_action(name, idb, arm, made)
            for path, index, group, pick in rows:
                _put(_new_fcurve(fcurves, path, index, group), frames, pick(read_))
            track, strip = _play(idb, act, slot, start, end, made)
            new.append((act, name, idb, track, strip))
        _record(arm, start, end, new)
    except BaseException:
        def record():
            if before is not None:
                arm[PROP_BAKE] = before
            elif PROP_BAKE in arm:
                del arm[PROP_BAKE]

        _undo(record, [(lambda x=t: x[0].animation_data.nla_tracks.remove(x[1])) if kind == "track"
                       else (lambda x=t: bpy.data.actions.remove(x)) for kind, t in reversed(made)]
              + [(lambda t=thing, n=name: setattr(t, "name", n)) for thing, name in reversed(aside)]
              + [(lambda st=st, m=m: setattr(st, "mute", m)) for st, m in reversed(muted)])
        raise
    try:
        _drop(arm, old, keep_record=True)
    except Exception as exc:
        return f"the old bake couldn't all be removed ({exc}): what is left of it is muted and plays nothing"
    for thing, name in aside:       # what the old bake shared with the user's own (a strip of theirs on its track,
        try:                        # an action something else plays) stays: its name back, made unique if taken
            thing.name = name
        except ReferenceError:      # removed with the old bake
            continue
    return ""


def _undo(record, steps: list) -> None:
    """Roll back: each step tried on its own, so one that fails doesn't stop the others, then the record."""
    for step in [*steps, record]:
        try:
            step()
        except Exception:
            continue


def _record(arm, start: int, end: int, new: list) -> None:
    """The armature's bake record: its range and its strips (datablock, action, track and strip names)."""
    arm[PROP_BAKE] = {"start": start, "end": end,
                      "strips": [{"id": idb, "action": act, "track": track.name, "strip": strip.name}
                                 for act, _, idb, track, strip in new]}


# --------------------------------------------------------------------------- the bake


class Bake:
    """A bake in progress, one frame per step(), so the operator can show progress and stop on Esc. Nothing in the
    file changes until finish(); cancel() (or a failure) puts the frame and the character back as they were."""

    def __init__(self, arm, scene, start: int, end: int):
        if end < start:
            raise ValueError(f"The frame range ends ({end}) before it starts ({start})")
        self.arm, self.scene = arm, scene
        self.frames = np.arange(start, end + 1, dtype=np.float32)
        self.saved = snapshot(arm, scene)
        self.what = None
        self.done = 0
        self.bones, self.keys, self.maps = [], {}, {}

    def step(self) -> bool:
        """Read the next frame. False once every frame is read. After the first, raises Refused when the keys
        wouldn't play (check_playable)."""
        if self.done >= len(self.frames):
            return False
        with rig.handlers_paused():
            self.scene.frame_set(int(self.frames[self.done]))
            lods = (rig.rig_lod(self.arm, "body"), rig.rig_lod(self.arm, "head"))
            if self.what is not None and lods != self.lods:     # an animated LOD: other bones and meshes from here
                raise Refused(f"The Face Rig LOD of {self.arm.name} changes at frame {int(self.frames[self.done])} "
                              f"(it is animated): bake a range where it doesn't, or remove its keys")
            if self.what is None:
                for kind in ("body", "head"):       # only the rigs that run in this bake count
                    rt = rig.cached_runtime(self.arm, kind)
                    if rt is not None:
                        rt.last_key = None
            rig.update_rig(self.arm, force=True, baked_too=True)     # a bake again reads the rigs, not the bake
            first = self.what is None
            if first:
                self.what, self.lods = targets(self.arm), lods
            bones, keys, maps = read(self.arm, self.what)
        if first:
            if not (self.what["bones"] or self.what["keys"] or self.what["maps"]):
                raise Refused(f"The rigs of {self.arm.name} didn't run: nothing to bake")
            check_playable(self.arm, self.what)
            _bake_strips(self.arm)
        self.bones.append(bones)
        for k, v in keys.items():
            self.keys.setdefault(k, []).append(v)
        for o, v in maps.items():
            self.maps.setdefault(o, []).append(v)
        self.done += 1
        return self.done < len(self.frames)

    def finish(self) -> str:
        """Write the keys: the character plays them from now on, its rigs held (rig.baked), and the frame shows them.
        What the rigs read is put back as it was. If writing fails, everything is put back. Returns what is left of
        the old bake, if it couldn't all be removed (write), else ""."""
        try:
            left = write(self.arm, self.what, self.frames, np.stack(self.bones),
                         {k: np.stack(v) for k, v in self.keys.items()}, {o: np.stack(v) for o, v in self.maps.items()})
        except BaseException:
            restore(self.arm, self.scene, self.saved)
            raise
        try:
            restore(self.arm, self.scene, self.saved, self.what)
        except Exception as exc:
            raise Written(f"baked, but the frame and the controls couldn't all be put back: {exc}") from exc
        return left

    def cancel(self) -> None:
        restore(self.arm, self.scene, self.saved)


def _armature(op, context):
    """The armature named by the operator (that one or none), else the active object, else the scene's only rig."""
    if op.armature:
        return bpy.data.objects.get(op.armature)
    arm = context.active_object
    if arm is None or not arm.get(rig.PROP_RIG):
        rigs = [o for o in context.scene.objects if o.type == "ARMATURE" and o.get(rig.PROP_RIG)]
        arm = rigs[0] if len(rigs) == 1 else arm
    return arm


def _range(op, scene) -> tuple[int, int]:
    return (op.frame_start if op.frame_start >= 0 else scene.frame_start,
            op.frame_end if op.frame_end >= 0 else scene.frame_end)


class MFB_OT_bake_rig(bpy.types.Operator):
    """Key what the body and face rigs write on every frame (bones, shape keys, wrinkle values) in actions of their
    own, so the animation plays and renders without the rig running. Esc stops it and changes nothing"""
    bl_idname = "mfb.bake_rig"
    bl_label = "Bake Rig Animation"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active one)")
    frame_start: IntProperty(name="Start", default=-1, description="First frame; -1: the scene's")
    frame_end: IntProperty(name="End", default=-1, description="Last frame; -1: the scene's")

    _bake = None
    _timer = None
    _hold = None

    def _begin(self, context) -> bool:
        if _running is not None:
            self.report({"ERROR"}, f"A bake of {_running.arm.name} is running: wait for it, or press Esc, then bake "
                        f"again")
            return False
        arm = _armature(self, context)
        why = problem(arm, context.scene)
        if why:
            self.report({"ERROR"}, why)
            return False
        try:
            self._bake = Bake(arm, context.scene, *_range(self, context.scene))
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return False
        return True

    def _done(self) -> set:
        b = self._bake
        try:
            left = b.finish()
        except Written as exc:
            self.report({"ERROR"}, f"{b.arm.name}: {exc}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Bake failed, nothing changed: {exc}")
            return {"CANCELLED"}
        done = f"Baked {b.arm.name}: frames {int(b.frames[0])}-{int(b.frames[-1])}"
        self.report({"WARNING"} if left else {"INFO"}, f"{done}, but {left}" if left else done)
        return {"FINISHED"}

    def _failed(self, exc) -> set:
        b = self._bake
        b.cancel()
        if isinstance(exc, Refused):
            self.report({"ERROR"}, f"Nothing baked: {exc}")
        else:
            self.report({"ERROR"}, f"Bake failed at frame {int(b.frames[min(b.done, len(b.frames) - 1)])}, nothing "
                                   f"changed: {exc}")
        return {"CANCELLED"}

    def execute(self, context):
        if not self._begin(context):
            return {"CANCELLED"}
        try:
            while self._bake.step():
                pass
        except Exception as exc:
            return self._failed(exc)
        return self._done()

    def invoke(self, context, event):
        global _running
        if not self._begin(context):
            return {"CANCELLED"}
        wm = context.window_manager
        _running = self._bake
        self._hold = ExitStack()            # no rig runs between ticks: another character's would at a sampled frame
        self._hold.enter_context(rig.handlers_paused())
        try:
            wm.progress_begin(0, len(self._bake.frames))
            self._timer = wm.event_timer_add(0.01, window=context.window)
            wm.modal_handler_add(self)
        except BaseException:
            try:
                self._bake.cancel()
            finally:
                self._end_modal(context)
            raise
        return {"RUNNING_MODAL"}

    def _end_modal(self, context) -> None:
        global _running
        if _running is self._bake:
            _running = None
        if self._hold is not None:
            self._hold.close()
            self._hold = None
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.area is not None:
            context.area.header_text_set(None)

    def cancel(self, context):
        """Blender ends the bake itself (another file opened, the window closed): the live rig runs again."""
        try:
            if self._bake is not None:
                self._bake.cancel()
        except ReferenceError:              # the character went with the file
            pass
        finally:
            self._end_modal(context)

    def modal(self, context, event):
        if event.type == "ESC":
            try:
                self._bake.cancel()
            finally:
                self._end_modal(context)
            self.report({"INFO"}, "Bake stopped: nothing changed")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"RUNNING_MODAL"}
        b = self._bake
        until = time.perf_counter() + STEP_SECONDS
        try:
            more = True
            while more and time.perf_counter() < until:
                more = b.step()
        except Exception as exc:
            self._end_modal(context)
            return self._failed(exc)
        context.window_manager.progress_update(b.done)
        if context.area is not None:
            context.area.header_text_set(f"Baking {b.arm.name}: frame {b.done}/{len(b.frames)} (Esc to stop)")
        if more:
            return {"RUNNING_MODAL"}
        self._end_modal(context)
        return self._done()


class MFB_OT_unbake_rig(bpy.types.Operator):
    """Remove the character's baked actions (its own actions stay): its rigs run live again, from now"""
    bl_idname = "mfb.unbake_rig"
    bl_label = "Un-bake"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(description="The character's armature (default: the active one)")

    def execute(self, context):
        arm = _armature(self, context)
        if arm is None or not arm.get(rig.PROP_RIG):
            self.report({"ERROR"}, "Pick an assembled character")
            return {"CANCELLED"}
        if _running is not None:
            self.report({"ERROR"}, f"A bake of {_running.arm.name} is running: wait for it, or press Esc, then try "
                        f"again")
            return {"CANCELLED"}
        left = ""
        try:
            n = remove(arm)
        except Refused as exc:
            self.report({"ERROR"}, f"Nothing removed: {exc}")
            return {"CANCELLED"}
        except Written as exc:
            n, left = 0, str(exc)
        except Exception as exc:
            self.report({"ERROR"}, f"Un-bake failed, {arm.name} is still baked: {exc}")
            return {"CANCELLED"}
        done = f"{arm.name}: {left}" if left else f"Removed {n} baked actions of {arm.name}"
        try:
            rig.update_rig(arm, force=True)
        except rig.RigUpdateError as exc:
            self.report({"WARNING"}, f"{done}; the rig then failed: {exc}")
            return {"FINISHED"}
        if left:
            self.report({"WARNING"}, done)
            return {"FINISHED"}
        self.report({"INFO"}, f"Removed {n} baked actions of {arm.name}")
        return {"FINISHED"}


CLASSES = (MFB_OT_bake_rig, MFB_OT_unbake_rig)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Game LOD preview: the face, or the body, at the level of detail the game shows, run by RigLogic at that level.

The Expression Editor sculpts on LOD 0, where the corrective shapes are. A game can show the face at a
lower level of detail, where RigLogic evaluates fewer rows: such a LOD can have no blend shapes at all,
fewer joints and fewer wrinkle maps (core.expression.lod_reach counts what is left).

The preview runs the face's RigLogic at the game LOD (rig.rig_lod) and shows that LOD's head meshes
instead of the others, in the viewport only, through a collection of its own linked under the scene's
collection, excluded from the other view layers the scene has then, and removed when the preview stops.
A mesh of that LOD the character was assembled with is linked into that collection; a missing one is built
there from the head's working DNA, marked with PROP_BUILT, left out of Export to Unreal and of DNA writes, and
removed when the preview stops. The meshes the preview brings in can't be selected and don't render. The
character's sculpt meshes are hidden too.

Body Game LOD (body_lod_ui) previews the body the same way: the body DNA's meshes of that LOD, its RigLogic at that LOD
(fewer helper joints and RBF solvers; core.body_lod counts what is left), the bones it no longer drives at rest. Both
share one preview state per character (its "kind" says which rig it shows), so starting one ends the other, on the
character's other armature too when its head and body have a skeleton each.

The armature's preview state (rig.PROP_LOD_PREVIEW) and the marks on the objects the preview hides or brings in
hold pointers, not names: to the objects, the armature, the scene and the collection. The scene the preview
started in names its armature (rig.PROP_PREVIEWS), so a copy of the armature isn't taken for the one previewing
(rig.preview_owner). A view layer is found again by an id it carries; a copy of the layer carries it too, and gets
the hidden objects back as well.
Stopping therefore works after renames, from another view layer, after the .blend file is saved and opened
again, and one character's preview leaves another's alone.

The first time the preview's RigLogic writes, rig._write_outputs records the location, Euler rotation and scale
of the bones it is about to change (those it drives, and those LOD 0 or the character's own LOD drive that it
puts at rest), and the wrinkle values of the face root; each write records what it left (state["out"]), and the
shape weights of each mesh datablock and the wrinkle values of each object it writes for the first time.
Stopping gives the bones back their transforms, except to bones a rig of the character writes then, and to a
bone posed since the preview's rig last left it. Meshes the preview hid keep their shape weights and wrinkle
values meanwhile; the meshes it wrote, the face root and the armature get theirs back when the face rig doesn't
write them as it stops (its DNA can't be read, or the mesh was taken off the armature), unless another
character's face rig has them now. Reading or editing the head's DNA in the Pose Editor ends the preview first
(pose_ui.bone_delta, pose_ui.commit).
"""
from __future__ import annotations

import uuid

import bpy
import numpy as np

from . import meshio as MIO
from ..core.space import Space
from . import rig
from .build import FOLLOW, PROP_MESH_INDEX, PROP_ROLE, BuildOptions, build_mesh

PROP_GAME_LOD = "mfb_game_lod"          # armature: the LOD the game shows the face at
PROP_BODY_LOD = "mfb_body_game_lod"     # armature: the LOD the game shows the body at (Body Game LOD)
PROP_BUILT = rig.PROP_PREVIEW_MESH      # mesh object (and its mesh) built for the preview only: the preview's id
PROP_HIDDEN = rig.PROP_PREVIEW_HIDDEN    # object the preview hid: {"owner", "scene", "layer_ids", "selected"}
PROP_SHOWN = "mfb_game_lod_shown"       # assembled mesh the preview brought in: {"owner", "hide_render", ...}
PROP_LAYER_ID = "mfb_game_lod_layer"    # view layer: an id marks find it by, through renames
SCULPT = "mfb_sculpt_for"               # Expression Editor sculpt mesh
SCULPT_RIG = "mfb_sculpt_rig"           # sculpt mesh: the armature it was made for


def game_lod(arm) -> int:
    return int(arm.get(PROP_GAME_LOD, 0))


def previewing(arm, kind: str | None = None) -> bool:
    """Whether the armature runs a game LOD preview: of either rig, or of the given one ("head" or "body")."""
    state = rig.preview_state(arm)
    return state is not None and (kind is None or rig.preview_kind(state) == kind)


def preview_kind(arm) -> str | None:
    """Which rig the armature's game LOD preview shows ("head" or "body"), or None without one."""
    state = rig.preview_state(arm)
    return rig.preview_kind(state) if state is not None else None


def panel(arm) -> str:
    """Where the armature's game LOD preview is switched off: the Expression Editor, or Body Game LOD."""
    return "Body Game LOD, under Body Shape" if preview_kind(arm) == "body" else "Expression Editor"


def preview_lod(arm) -> int | None:
    state = rig.preview_state(arm)
    return int(state["lod"]) if state else None


def built_count(arm) -> int:
    state = rig.preview_state(arm)
    return len(_objects(state, "built")) if state else 0


def set_game_lod(arm, dna, lod: int) -> tuple[int, tuple[int, bool] | None]:
    """Set the game LOD (clamped to the head DNA's LODs); a running preview moves to it. Returns the LOD, and
    start()'s result when the preview moved."""
    lod = max(0, min(int(lod), dna.descriptor.lod_count - 1))
    arm[PROP_GAME_LOD] = lod
    if previewing(arm, "head") and preview_lod(arm) != lod and not rig.baked(arm):  # a baked character's rigs don't run
        return lod, start(arm, dna, lod)
    return lod, None


def body_lod(arm) -> int:
    return int(arm.get(PROP_BODY_LOD, 0))


def set_body_lod(arm, dna, lod: int) -> tuple[int, tuple[int, bool] | None]:
    """Set the body's game LOD (clamped to the body DNA's LODs); a running body preview moves to it. Returns the LOD,
    and start()'s result when the preview moved."""
    lod = max(0, min(int(lod), dna.descriptor.lod_count - 1))
    arm[PROP_BODY_LOD] = lod
    if previewing(arm, "body") and preview_lod(arm) != lod and not rig.baked(arm):
        return lod, start(arm, dna, lod, "body")
    return lod, None


def _meshes(arm, kind: str) -> list[bpy.types.Object]:
    """The assembled meshes of the head's DNA, or of the body's."""
    return [o for o in arm.children if o.type == "MESH" and PROP_MESH_INDEX in o
            and (o.get(PROP_ROLE) == "body") == (kind == "body")]


def _head_meshes(arm) -> list[bpy.types.Object]:
    return _meshes(arm, "head")


def partners(arm) -> list[bpy.types.Object]:
    """The character's other armature when its head and body have a skeleton each: the head's bones follow the
    body's (build.follow_bones)."""
    def follows(a, b) -> bool:
        return any((c := pb.constraints.get(FOLLOW)) is not None and c.target == b for pb in a.pose.bones)
    return [o for o in bpy.data.objects if o != arm and o.type == "ARMATURE" and (follows(o, arm) or follows(arm, o))]


def _space(dna, meshes) -> Space:
    """The space the character was assembled in: metres, or centimetres (Units in the Character Assembler),
    told by the size of an assembled mesh against its DNA geometry."""
    metric = Space.for_dna(dna, True)
    for o in meshes:
        mi = int(o[PROP_MESH_INDEX])
        src = dna.meshes[mi] if mi < len(dna.meshes) else None
        if src is None or len(src.positions) != len(o.data.vertices) or not len(src.positions):
            continue
        co = MIO.positions(o.data)
        ref = float(np.ptp(metric.points(src.positions), axis=0).max())
        if ref > 0:
            return Space.for_dna(dna, float(np.ptp(co, axis=0).max()) / ref < 10.0)
    return Space.for_dna(dna, bpy.context.scene.unit_settings.scale_length > 0.1)


def _layer_id(layer, scene) -> str:
    """The view layer's id, made if it has none. One it shares with another layer (a copy made with Copy Settings
    carries the custom properties of the layer it copies) is made anew, and marks of a running preview that name
    the shared id name the new one too, since they may have been made in either layer."""
    lid = layer.get(PROP_LAYER_ID)
    if lid and not any(vl != layer and vl.get(PROP_LAYER_ID) == lid for vl in scene.view_layers):
        return lid
    new = layer[PROP_LAYER_ID] = uuid.uuid4().hex
    for o in bpy.data.objects if lid else ():
        mark = o.get(PROP_HIDDEN)
        if mark and lid in list(mark.get("layer_ids", [])):
            mark["layer_ids"] = [*mark["layer_ids"], new]
    return new


def _hide(obj, arm, scene, layer, layer_id: str) -> None:
    obj[PROP_HIDDEN] = {"owner": arm, "scene": scene, "layer_ids": [layer_id],
                        "selected": obj.select_get(view_layer=layer)}
    obj.hide_set(True, view_layer=layer)


def _show(obj, coll, arm) -> bool:
    """Show an assembled mesh that sits in a hidden collection by linking it into the preview's collection."""
    coll.objects.link(obj)
    if not obj.visible_get():                       # hidden some other way: build a copy instead
        coll.objects.unlink(obj)
        return False
    obj[PROP_SHOWN] = {"owner": arm, "hide_render": obj.hide_render, "hide_select": obj.hide_select}
    obj.hide_render = obj.hide_select = True
    return True


def sculpts(arm, objects) -> list[bpy.types.Object]:
    """Sculpt meshes made for this armature. One made before sculpts recorded their armature counts only when this
    is the file's only head rig, since it can't tell whose it is."""
    alone = all(o == arm for o in bpy.data.objects if o.type == "ARMATURE" and o.get("mfb_head_dna"))
    return [o for o in objects if SCULPT in o and (o.get(SCULPT_RIG) == arm if SCULPT_RIG in o else alone)]


def _objects(state, kind: str) -> list[bpy.types.Object]:
    """The objects of a kind ("built", "shown", "hidden") the preview state points to and that still exist."""
    group = state.get(kind) or {}
    return [o for o in group.values() if o is not None]


def _running(arm, sid) -> list[bpy.types.Object]:
    """The other armatures running a preview with this id: a full copy of the scene, or a copy nothing tells apart."""
    return [a for a in bpy.data.objects if a != arm and a.type == "ARMATURE"
            and (s := rig.preview_state(a)) is not None and s.get("id") == sid] if sid is not None else []


def copies_kept(arm) -> set[bpy.types.Object]:
    """The user's copies of the meshes this armature's preview built. They carry PROP_BUILT as those do, but ending
    the preview leaves them, as ordinary meshes (see stop)."""
    state = rig.preview_state(arm)
    sid = state.get("id") if state else None
    if sid is None:
        return set()
    built, running = set(_objects(state, "built")), _running(arm, sid)
    return {o for o in bpy.data.objects if o.get(PROP_BUILT) == sid and o not in built
            and o.get(rig.PROP_PREVIEW_OWNER) not in running}


def _edited(arm, state) -> set[str]:
    """Bones the preview's rig wrote that were posed by hand since its last write (state["out"])."""
    names = list(state.get("out_bones", []))
    out = np.asarray(state.get("out", []), np.float32)
    if not names or out.size != 9 * len(names):
        return set()
    pbs = arm.pose.bones
    return {name for name, was in zip(names, out.reshape(-1, 9))
            if (pb := pbs.get(name)) is not None and np.abs(np.float32(rig.pose_transforms(pb)) - was).max() > 1e-6}


def _run(arm) -> dict[str, bool]:
    """Run the character's body and face rigs, each on its own: one whose DNA can't be read (a file opened
    elsewhere) doesn't keep the other from running. Returns which of them wrote."""
    wrote = {"body": False, "head": False}
    for kind, update in (("body", rig.update_body), ("head", rig.update_face)):
        try:
            wrote[kind] = update(arm, force=True)
        except Exception as exc:
            print(f"[mfb] the {kind} rig of {arm.name} can't run: {exc}")
    return wrote


def _head_rig(obj, arm):
    """The other armature of a head a mesh was moved to (with a face board or not), or None."""
    p = obj.parent
    ok = p is not None and p != arm and p.type == "ARMATURE" and p.get("mfb_head_dna") and obj.get(PROP_ROLE) != "body"
    return p if ok else None


def _release_marks(owner) -> None:
    """Meshes the preview of `owner` brought in, and copies of them, render and select as before; marks of meshes it
    hid name it no more. A copy of the armature made with its meshes has marks naming the copy: when the copy's
    state is dropped, so are they."""
    for o in bpy.data.objects:
        mark = o.get(PROP_SHOWN)
        if mark is not None and mark.get("owner") == owner:
            o.hide_render, o.hide_select = bool(mark["hide_render"]), bool(mark["hide_select"])
            del o[PROP_SHOWN]


def _drop(arm) -> None:
    """Drop the state a copy of a previewing armature carries, and the marks naming the copy."""
    del arm[rig.PROP_LOD_PREVIEW]
    _release_marks(arm)
    for o in bpy.data.objects:
        mark = o.get(PROP_HIDDEN)
        if mark and mark.get("owner") == arm:
            del o[PROP_HIDDEN]


def _as_released(pb) -> bool:
    """Whether a bone is as the preview's rig left it when it put the bone at rest."""
    return (max(abs(v) for v in (*pb.location, *pb.rotation_euler)) < 1e-6
            and max(abs(v - 1.0) for v in pb.scale) < 1e-6)


def start(arm, dna, lod: int, kind: str = "head") -> tuple[int, bool]:
    """Show the face (`kind` "head", `dna` the head's) or the body ("body", the body's DNA) at `lod`, ending any game
    LOD preview of the character first. Returns how many meshes were built for the preview, and whether that rig ran
    (the face's doesn't without a face board in Face Board mode; neither does while the Pose Editor holds it)."""
    stop(arm)
    for other in partners(arm):                     # one preview per character
        stop(other)
    scene, layer = bpy.context.scene, bpy.context.view_layer
    d = dna.definition
    wanted = {int(m) for m in d.lod_meshes.for_lod(lod)}
    meshes = _meshes(arm, kind)
    visible = [o for o in meshes if o.visible_get()]
    have = {int(o[PROP_MESH_INDEX]) for o in visible}
    by_part: dict[str, bpy.types.Object] = {}       # an assembled mesh per part, for materials and wrinkles
    for o in sorted(meshes, key=lambda o: int(o[PROP_MESH_INDEX])):
        by_part.setdefault(d.mesh_names[int(o[PROP_MESH_INDEX])].split("_lod")[0], o)
    sid = uuid.uuid4().hex                          # copies of the armature or of its meshes carry it
    coll = bpy.data.collections.new(f"{arm.name} {'body ' if kind == 'body' else ''}game LOD {lod}")
    coll[rig.PROP_PREVIEW_OWNER] = arm
    scene.collection.children.link(coll)
    for vl in scene.view_layers:                    # the original meshes are hidden in this view layer only
        lc = vl.layer_collection.children.get(coll.name)
        if vl != layer and lc is not None:
            lc.exclude = True
    shown, built, hidden = [], [], []
    for o in meshes:                                # assembled, but in a hidden LOD collection
        mi = int(o[PROP_MESH_INDEX])
        if mi in wanted and mi not in have and _show(o, coll, arm):
            have.add(mi)
            shown.append(o)
    space = _space(dna, meshes)
    for mi in sorted(wanted - have):
        if mi >= len(dna.meshes) or dna.meshes[mi] is None:
            continue
        src = by_part.get(d.mesh_names[mi].split("_lod")[0])
        obj = build_mesh(dna, space, mi, coll, arm, BuildOptions())
        obj[PROP_ROLE] = kind
        obj[PROP_BUILT] = obj.data[PROP_BUILT] = sid
        obj[rig.PROP_PREVIEW_OWNER] = arm           # copies made with the armature name the copy
        obj.hide_render = obj.hide_select = True    # viewport only, and no edit on a mesh that goes away
        if src is not None:
            for mat in src.data.materials:
                obj.data.materials.append(mat)
            for key in src.keys():
                if key == "mfb_wrinkles" or key.startswith("wm_"):
                    obj[key] = src[key]
        built.append(obj)
    layer_id = _layer_id(layer, scene)
    for o in visible:
        if int(o[PROP_MESH_INDEX]) not in wanted:
            _hide(o, arm, scene, layer, layer_id)
            hidden.append(o)
    for o in sculpts(arm, scene.objects) if kind == "head" else ():     # a sculpt in progress sits where the face is
        if o.visible_get():
            _hide(o, arm, scene, layer, layer_id)
            hidden.append(o)
    if rig.PROP_PREVIEWS not in scene:
        scene[rig.PROP_PREVIEWS] = {}
    scene[rig.PROP_PREVIEWS][sid] = arm
    arm[rig.PROP_LOD_PREVIEW] = {"lod": int(lod), "kind": kind, "collection": coll, "id": sid, "scene": scene,
                                 **{k: {str(i): o for i, o in enumerate(objs)} for k, objs in
                                    (("built", built), ("shown", shown), ("hidden", hidden))}}
    return len(built), _run(arm)[kind]


def _origin_layers(mark) -> list:
    """The view layers of the mark's scene carrying an id of the one the mark was made in: that layer, whatever
    its name now, and copies of it made since (Copy Settings copies its hidden objects too)."""
    scene = mark.get("scene")
    ids = set(mark.get("layer_ids", []))
    return [vl for vl in scene.view_layers if vl.get(PROP_LAYER_ID) in ids] if scene is not None else []


def _remove_collection(coll) -> None:
    """Remove the preview's collection. What would leave a scene with it (an object or collection the user put
    there, a mesh of the character taken out of its own collection meanwhile) goes to that scene's collection."""
    for scene in bpy.data.scenes:
        tree = [scene.collection, *scene.collection.children_recursive]
        if coll not in tree:
            continue
        others = [c for c in tree if c != coll]
        for o in coll.objects:
            if not any(c.objects.get(o.name) == o for c in others):
                scene.collection.objects.link(o)
        for c in coll.children:
            if not any(p.children.get(c.name) == c for p in others):
                scene.collection.children.link(c)
    bpy.data.collections.remove(coll)


def stop(arm) -> None:
    """Back to the meshes, rig LOD and bone poses the character had before the preview."""
    state = arm.get(rig.PROP_LOD_PREVIEW)
    if not state:
        return
    if rig.preview_state(arm) is None:              # copied from the armature previewing: not this one's preview
        _drop(arm)
        return
    coll = state.get("collection")
    pose = {name: list(values) for name, values in state.get("pose", {}).items()}
    held = {name: list(values) for name, values in state.get("held", {}).items()}   # posed by hand, then reopened
    released = set(state.get("released", []))
    keys = [(e.get("mesh"), e["values"].to_dict()) for e in (state.get("keys") or {}).values()]
    wrinkles = [(e.get("object"), {"values": e["values"].to_dict(), "absent": list(e["absent"])})
                for e in (state.get("maps") or {}).values()]
    maps = state["face_maps"].to_dict() if "face_maps" in state else None
    built, hidden = _objects(state, "built"), _objects(state, "hidden")
    edited = _edited(arm, state)
    sid = state.get("id")
    for o in bpy.data.objects:      # copies of this armature carry this state, but aren't previewing (a full copy
        other = o.get(rig.PROP_LOD_PREVIEW) if o != arm and o.type == "ARMATURE" else None     # of the scene is)
        if other and sid is not None and other.get("id") == sid and rig.preview_state(o) is None:
            _drop(o)
    scene = state.get("scene")                      # the scene no longer names it (after its copies are told apart)
    started = scene.get(rig.PROP_PREVIEWS) if scene is not None and sid is not None else None
    if started is not None and sid in started:
        del started[sid]
    running = _running(arm, sid)
    for o in built:
        if o.get(rig.PROP_PREVIEW_OWNER) in running:   # another armature's, carrying this state too
            continue
        me = o.data
        bpy.data.objects.remove(o)
        if me is not None and me.users == 0 and me.get(PROP_BUILT) == sid:
            bpy.data.meshes.remove(me)
    # a copy of one of its meshes is the user's: an ordinary mesh, but one another running preview made (a full copy
    # of the scene names the copied armature)
    for o in bpy.data.objects if sid is not None else ():
        if o.get(PROP_BUILT) == sid and o.get(rig.PROP_PREVIEW_OWNER) not in running:
            del o[PROP_BUILT]
            o.hide_render = o.hide_select = False
    for me in [me for me in bpy.data.meshes if me.get(PROP_BUILT) == sid] if sid is not None else ():
        if me.users == 0:                           # one a preview mesh was given another instead of
            bpy.data.meshes.remove(me)
        elif not any(o.get(PROP_BUILT) == sid for o in bpy.data.objects if o.data == me):
            del me[PROP_BUILT]                      # kept by an ordinary object, or a fake user: the user's
    if coll is not None:
        _remove_collection(coll)                    # and with it, the links the preview made
    _release_marks(arm)             # what it brought in, and copies of it made since
    for o in hidden:
        mark = o.get(PROP_HIDDEN)
        if mark is None or mark.get("owner") != arm:
            continue
        for layer in _origin_layers(mark):          # never a layer it wasn't hidden in
            o.hide_set(False, view_layer=layer)
            if mark["selected"] and layer.objects.get(o.name) == o:
                o.select_set(True, view_layer=layer)
        del o[PROP_HIDDEN]
    for o in bpy.data.objects:      # a copy of a mesh it hid carries the mark, but the preview never hid the copy
        mark = o.get(PROP_HIDDEN)
        if mark and mark.get("owner") == arm:
            del o[PROP_HIDDEN]
    del arm[rig.PROP_LOD_PREVIEW]
    # a rig that can't run leaves its poses to come back; a baked character's rigs don't run (what it showed as the
    # preview started comes back, its bake then plays on)
    wrote = {"body": False, "head": False} if rig.baked(arm) else _run(arm)
    own = set()                                     # bones the character's rigs have just written
    for kind, ran in wrote.items():
        rt = rig.cached_runtime(arm, kind)
        if ran and rt is not None:
            own |= rig.driven_bones(rt)
    pbs = arm.pose.bones
    for name, values in pose.items():
        i = pbs.find(name)
        if i < 0 or i in own or name in edited or (name in released and not _as_released(pbs[i])):
            continue
        rig.set_pose_transforms(pbs[i], held.get(name, values))
    rewritten = set(rig.face_meshes(arm)) if wrote["head"] else set()
    written = {o.data for o in rewritten}
    results = {}
    def elsewhere(o, idb) -> bool:
        """Whether a mesh is another head's now: one previewing with this id gives it back as that preview ends;
        another gives it what its face rig gives it now (its bones untouched), or, baked, keeps what its bake shows
        on `idb` (the object's wrinkle values or its shape keys) if its bake has it. If that face rig doesn't run, or
        the bake doesn't have it, the mesh gets back what it had."""
        other = _head_rig(o, arm)
        if other is None:
            return False
        if other in running:
            return True
        if rig.baked(other):
            info = other.get(rig.PROP_BAKE)
            return any(r.get("id") == idb for r in info.get("strips", []))
        if other not in results:
            try:
                results[other] = rig.face_result(other)
            except Exception as exc:
                print(f"[mfb] the head rig of {other.name} can't run: {exc}")
                results[other] = None
        if results[other] is None or o not in rig.face_meshes(other):
            return False
        rig.write_meshes(*results[other], [o])
        return True

    # shape weights go back to the set of shape keys they were recorded from (the last one recorded on each mesh
    # datablock, which keeps its mark; a set made anew has none), whichever object uses it now, by key name (keys may
    # have been added or moved since); wrinkle values per object, but where the face rig has just written them
    latest = {}
    for me, values in keys:
        if me is not None:
            latest[me] = values
    for me, values in latest.items():
        key = me.shape_keys
        marks = key.get(rig.PROP_PREVIEW_KEYS) if key is not None else None
        if marks is None or sid not in marks:
            continue
        if not running:                             # a preview running with this id still needs the mark
            del marks[sid]
            if not marks:
                del key[rig.PROP_PREVIEW_KEYS]
        if me in written or any(elsewhere(o, key) for o in bpy.data.objects if o.data == me):
            continue
        for k in key.key_blocks:
            if k.name in values:
                k.value = float(values[k.name])
        me.update_tag()
    for o, saved in wrinkles:
        if o is not None and not (o in rewritten and o.get("mfb_wrinkles")) and not elsewhere(o, o):
            rig.set_map_values(o, saved)
            o.update_tag()
    if maps is not None and not wrote["head"]:
        rig.set_face_maps(arm, maps)

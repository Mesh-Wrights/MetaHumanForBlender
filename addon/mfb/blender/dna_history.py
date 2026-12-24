"""DNA History (MetaHuman sidebar): save a character's DNA as a version, and put a version back on the character.

Save Version copies every DNA file the character has (core.history) with a note. Restore puts a version back: its
files become the character's working copies (new files, as any edit writes: Ctrl+Z gives back the DNA with the
scene), and the scene's own copy of the DNA is updated in place on every mesh and bone the character was assembled
with:
  - the neutral shape and the normals;
  - the DNA's shape keys: changed ones, ones an edit added (removed) and ones it removed (added again);
  - the skin weights of the DNA's joints;
  - the rest position of the bones; on one skeleton, a joint the head and body share follows the body, as in assembly;
  - the Edit Layers list, as it was; a layer made since stays in it, off.
What stays: the mesh objects, the user's own shape keys (with their offset from the neutral), vertex groups and
colours, the animation, the clothes. All or nothing: what is checked is checked first, and if writing a file or
changing a mesh or a bone fails, everything is given back.
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Matrix

from . import build, edit_layers, game_lod, pose_ui, rig
from . import meshio as MIO
from .assemble import dna_role
from .ctx import set_mode
from ..core import history as H
from ..core import normals as N
from ..dna.reader import read_dna

PROP_ID = "mfb_history_id"          # armature: the character's id, which names the folder of its versions
CHANNELS = build.SHAPE_CHANNELS
MOVED_CM = 1e-3                     # a point or a joint this far from where the DNA has it (10 µm) has moved
TURNED = 1e-4                       # a bone's axes this far from the DNA's have turned: Blender keeps a bone's roll to
                                    # about 2e-5, so a bone set to the same frame twice moves by that much
WEIGHT_TOL = 1e-6


class _Refused(Exception):
    """A restore or a save that can't go ahead: nothing has changed."""


# --------------------------------------------------------------------------- the character


@dataclass
class Part:
    """One DNA of a character: the armature naming its file, under which property, and the Pose Editor's kind for
    it (None for a body assembled without its body rig, which names the file it was assembled from)."""
    role: str
    arm: object
    prop: str
    kind: str | None

    @property
    def path(self) -> str:
        return bpy.path.abspath(self.arm[self.prop])


@dataclass
class Character:
    armatures: list
    parts: dict[str, Part] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.armatures[0].name

    def meshes(self, role: str) -> list:
        """The meshes assembled from the role's DNA: never one a game LOD preview built, nor a mesh bound to the
        body or added by the user."""
        return [o for o in bpy.data.objects if o.type == "MESH" and o.parent in self.armatures
                and "mfb_mesh_index" in o and o.get("mfb_role", "head") == role and game_lod.PROP_BUILT not in o]


def is_character(obj) -> bool:
    return (obj is not None and obj.type == "ARMATURE"
            and bool(obj.get("mfb_head_dna") or obj.get(rig.PROP_BODY_DNA)
                     or (obj.get("mfb_role") in ("body", "combined") and obj.get("mfb_dna_path"))))


def _follows(head, body) -> bool:
    """Whether `head`'s bones follow `body`'s (split skeletons, build.follow_bones)."""
    return any(con.name.startswith(build.FOLLOW) and con.target == body
               for pb in head.pose.bones for con in pb.constraints)


def character(arm) -> Character | None:
    """The character an armature belongs to: with split skeletons, the head's armature and the body's."""
    if not is_character(arm):
        return None
    arms = [arm]
    for o in bpy.data.objects:
        if o is not arm and is_character(o) and (_follows(arm, o) or _follows(o, arm)):
            arms.append(o)
    arms.sort(key=lambda a: 0 if a.get("mfb_head_dna") else 1)        # the head's first: it names the character
    char = Character(arms)
    for a in arms:
        if a.get("mfb_head_dna") and "head" not in char.parts:
            char.parts["head"] = Part("head", a, "mfb_head_dna", "head")
    for a in arms:
        if "body" in char.parts:
            break
        if a.get(rig.PROP_BODY_DNA):
            char.parts["body"] = Part("body", a, rig.PROP_BODY_DNA, "body")
        elif a.get("mfb_role") in ("body", "combined") and a.get("mfb_dna_path"):
            char.parts["body"] = Part("body", a, "mfb_dna_path", None)
    return char


def character_id(char: Character, create: bool = False) -> str:
    """The id on the character's armatures; a new one when it has none and `create`."""
    found = next((a[PROP_ID] for a in char.armatures if a.get(PROP_ID)), "")
    if not found and create:
        found = H.new_id()
    if found:
        for a in char.armatures:
            if a.get(PROP_ID) != found:
                a[PROP_ID] = found
    return found


def blend_folder() -> str:
    """The .blend file's folder, or "" while it isn't saved."""
    return str(Path(bpy.path.abspath("//"))) if bpy.data.filepath else ""


def _state(context):
    return context.scene.mfb_history


def _arm(context):
    """The character the panel works on: the one picked, else the selected armature or the armature of the selected
    mesh."""
    st = _state(context)
    if is_character(st.armature):
        return st.armature
    obj = context.active_object
    for o in (obj, obj and obj.parent):
        if is_character(o):
            return o
    return None


def versions(char: Character) -> list[H.Version]:
    cid, folder = character_id(char), blend_folder()
    return H.versions(folder, cid) if cid and folder else []


def label(v: H.Version) -> str:
    return f"{v.time or v.id}{' - ' + v.note if v.note else ''}"


# --------------------------------------------------------------------------- what the DNA doesn't have yet


def _current_dna(part: Part):
    if part.kind is not None:
        return pose_ui.working_dna(part.arm, part.kind)
    return read_dna(part.path, blend_shapes=False)


def not_in_dna(char: Character) -> list[str]:
    """The meshes whose Basis isn't the neutral of the DNA in use: an edit not applied yet (a changed Basis). A
    version doesn't have it, and a restore replaces it."""
    out = []
    for role, part in char.parts.items():
        try:
            dna = _current_dna(part)
        except (OSError, ValueError):
            continue
        space = rig.character_space(part.arm, dna)
        tol = MOVED_CM * build._units_per_cm(dna, space)
        for obj in char.meshes(role):
            mi = int(obj["mfb_mesh_index"])
            if mi >= len(dna.meshes) or dna.meshes[mi] is None:
                continue
            want = space.points(dna.meshes[mi].positions)
            have = MIO.basis_positions(obj.data, np.float64)
            if have.shape == want.shape and np.abs(have - want).max(initial=0.0) > tol:
                out.append(obj.name)
    return out


# --------------------------------------------------------------------------- restore: what to change


@dataclass
class _MeshPlan:
    obj: object
    name: str                       # its DNA mesh's name
    src: object                     # the version's DNA mesh
    space: object
    channel_names: list
    joint_names: list
    skin: bool                      # its skin weights are the DNA's (assembled with an Armature modifier)


@dataclass
class _PartPlan:
    part: Part
    file: Path
    dna: object
    space: object
    meshes: list


def _plan(char: Character, version: H.Version) -> list[_PartPlan]:
    """Everything a restore changes, checked before anything is: raises _Refused with the reason."""
    if version.problem:
        raise _Refused(f"The version {label(version)} can't be restored: {version.problem}")
    for a in char.armatures:
        if rig.baked(a):
            raise _Refused(rig.baked_message(a))
        if a.get(rig.PROP_EDITING):
            raise _Refused(f"Finish editing the pose in the Pose Editor first: it holds the {a[rig.PROP_EDITING]} "
                           f"rig of {a.name} still")
    missing = sorted(set(char.parts) - set(version.files))
    extra = sorted(set(version.files) - set(char.parts))
    if missing or extra:
        has = " and ".join(sorted(version.files)) or "no"
        raise _Refused(f"The version has the {has} DNA, and {char.name} has the "
                       f"{' and '.join(sorted(char.parts))} DNA: it is another character's")
    plans = []
    for role, part in char.parts.items():
        file = version.file(role)
        try:
            dna = read_dna(file)
        except Exception as exc:                        # noqa: BLE001 - a damaged file can fail in many ways
            raise _Refused(f"The {role} DNA of the version can't be read ({exc})") from exc
        if dna.definition is None or dna_role(dna) != role:
            raise _Refused(f"The {role} DNA of the version isn't a {role} DNA")
        if part.kind is None and not (Path(part.path).is_file() and H.same_bytes(file, part.path)):
            raise _Refused(f"{part.arm.name} was assembled without its body rig, so its body DNA can't change: "
                           f"assemble it again with Body Rig on")
        space = rig.character_space(part.arm, dna)
        meshes = []
        for obj in char.meshes(role):
            mi = int(obj["mfb_mesh_index"])
            src = dna.meshes[mi] if 0 <= mi < len(dna.meshes) else None
            if src is None:
                raise _Refused(f"{obj.name} is mesh {mi} of the {role} DNA, which the version doesn't have")
            if obj.data.users > 1:
                raise _Refused(f"{obj.name} shares its mesh data with another object: make it single user "
                               f"(Object > Relations > Make Single User)")
            if obj.mode != "OBJECT" or obj.data.is_editmode:
                raise _Refused(f"{obj.name} is in {obj.mode.title()} Mode: go back to Object Mode")
            if not build.same_corners(obj.data, src):
                raise _Refused(f"{obj.name} no longer has the vertices of its DNA mesh, in their order: its "
                               f"topology was changed")
            skin = any(m.type == "ARMATURE" and m.object in char.armatures for m in obj.modifiers)
            meshes.append(_MeshPlan(obj, dna.definition.mesh_names[mi], src, space,
                                    dna.definition.blend_shape_channel_names,
                                    dna.definition.joint_names, skin))
        plans.append(_PartPlan(part, file, dna, space, meshes))
    for a in char.armatures:
        if a.mode != "OBJECT":
            raise _Refused(f"{a.name} is in {a.mode.title()} Mode: go back to Object Mode")
    return plans


def _rest(char: Character, plans: list[_PartPlan]) -> dict:
    """{armature: ({bone name: (matrix, length)}, how far its joints may be off them)} where assembling the version's
    DNA would put each bone: on one skeleton for head and body, the body's joints first."""
    by_role = {p.part.role: p for p in plans}
    out = {}
    for a in char.armatures:
        roles = [r for r in ("body", "head") if r in by_role and (by_role[r].part.arm is a
                                                                   or _built_from(a, r))]
        rest: dict = {}
        tol = 0.0
        for r in roles:
            p = by_role[r]
            d = p.dna.definition
            world = build.joint_rest_matrices(p.dna, p.space)
            cm = build._units_per_cm(p.dna, p.space)
            tol = tol or MOVED_CM * cm
            lengths = build._bone_lengths(world, d.joint_parents, cm)
            for j, name in enumerate(d.joint_names):
                rest.setdefault(name, (world[j], float(lengths[j])))
        if rest:
            out[a] = (rest, tol)
    return out


def _built_from(arm, role: str) -> bool:
    """Whether an armature's bones were built from the role's DNA."""
    kind = arm.get("mfb_role")
    return kind == "combined" or kind == role or (role == "head" and bool(arm.get("mfb_head_dna")))


# --------------------------------------------------------------------------- restore: changing the scene


class _Journal:
    """What a restore changed in the scene, to give it back if a later step fails."""

    def __init__(self):
        self.steps = []

    def add(self, undo) -> None:
        self.steps.append(undo)

    def undo(self) -> None:
        first = None
        for step in reversed(self.steps):
            try:
                step()
            except BaseException as exc:            # noqa: B036 - the others still run
                first = first or exc
        self.steps.clear()
        if first is not None:
            raise first


def _set_key(journal, kb, co) -> None:
    before = MIO.key_positions(kb)
    MIO.set_key_positions(kb, co)
    journal.add(lambda kb=kb, before=before: MIO.set_key_positions(kb, before))


def _weights(obj) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{vertex group name: (vertices, weights)}, read once over the mesh."""
    names = {g.index: g.name for g in obj.vertex_groups}
    found: dict[int, tuple[list, list]] = {}
    for v in obj.data.vertices:
        for g in v.groups:
            entry = found.setdefault(g.group, ([], []))
            entry[0].append(v.index)
            entry[1].append(g.weight)
    return {names[i]: (np.array(vs, np.int64), np.array(ws, np.float64)) for i, (vs, ws) in found.items()
            if i in names}


def _version_weights(m: _MeshPlan) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    per: dict[int, tuple[list, list]] = {}
    for v, (ws, js) in enumerate(zip(m.src.skin_weights, m.src.skin_joints)):
        for w, j in zip(ws.tolist(), js.tolist()):
            if w > 0.0:
                entry = per.setdefault(int(j), ([], []))
                entry[0].append(v)
                entry[1].append(w)
    return {m.joint_names[j]: (np.array(vs, np.int64), np.array(ws, np.float64)) for j, (vs, ws) in per.items()}


def _same_weights(a, b) -> bool:
    return (a is not None and b is not None and np.array_equal(a[0], b[0])
            and np.allclose(a[1], b[1], atol=WEIGHT_TOL, rtol=0.0))


def _put_group(obj, name: str, weights) -> None:
    """Make the vertex group `name` hold exactly `weights` ((vertices, weights)), or remove it for None."""
    vg = obj.vertex_groups.get(name)
    if weights is None:
        if vg is not None:
            obj.vertex_groups.remove(vg)
        return
    if vg is None:
        vg = obj.vertex_groups.new(name=name)
    else:
        vg.remove(list(range(len(obj.data.vertices))))
    for v, w in zip(weights[0].tolist(), weights[1].tolist()):
        vg.add((v,), w, "REPLACE")


def _restore_weights(journal, m: _MeshPlan) -> None:
    obj = m.obj
    have = _weights(obj)
    want = _version_weights(m)
    for name in sorted(set(m.joint_names) & (set(have) | set(want))):
        if _same_weights(have.get(name), want.get(name)):
            continue
        before = have.get(name)
        _put_group(obj, name, want.get(name))
        journal.add(lambda obj=obj, name=name, before=before: _put_group(obj, name, before))


def _named_for(key: str, channel: str) -> bool:
    """Whether a shape key has a channel's name, as Blender gives it: cut when it is long, numbered (".001") when
    another key had it."""
    return any(k == channel or len(k.encode()) >= 55 and channel.startswith(k)
               for k in (key, re.sub(r"\.\d{3,}$", "", key)))


def _restore_mesh(journal, m: _MeshPlan, remove: list) -> None:
    """Put the version's neutral, shape keys, skin weights and normals on one mesh. Shape keys to remove go into
    `remove` ([(object, key name)]): the last step of a restore, once nothing else can fail."""
    obj, me, src, space = m.obj, m.obj.data, m.src, m.space
    basis = space.points(src.positions).astype(np.float32)
    keys = me.shape_keys.key_blocks if me.shape_keys else None
    channels = dict(obj[CHANNELS]) if CHANNELS in obj else None
    before_channels = None if channels is None else dict(channels)

    old_co = MIO.positions(me)
    if keys is not None:
        shift = basis - MIO.key_positions(keys[0])
        moved = bool(np.abs(shift).max(initial=0.0) > 0.0)
        for kb in list(keys)[1:]:
            if moved and (channels is None or kb.name not in channels):     # the user's own: keeps its offset
                _set_key(journal, kb, MIO.key_positions(kb) + shift)
        _set_key(journal, keys[0], basis)
    MIO.set_positions(me, basis)
    journal.add(lambda me=me, co=old_co: (MIO.set_positions(me, co), me.update()))

    if channels is not None:
        targets = {int(t.channel): t for t in src.blend_shapes}
        made, others = set(), []

        def give(kb, ch) -> None:
            co = basis.copy()
            t = targets[ch]
            if len(t.vertex_indices):
                co[t.vertex_indices] += space.directions(t.deltas).astype(np.float32) * space.s
            if not np.array_equal(MIO.key_positions(kb), co):
                _set_key(journal, kb, co)
            made.add(ch)
        for name, ch in list(channels.items()):
            kb = keys.get(name) if keys is not None else None
            if kb is None:
                del channels[name]                      # the key is gone: added again below if the version has it
            elif int(ch) in targets and _named_for(name, m.channel_names[int(ch)]):
                give(kb, int(ch))
            else:
                others.append(name)
        for name in others:             # an edit gives a new shape the next free number: the version may have this
            own = [ch for ch in targets if ch not in made and _named_for(name, m.channel_names[ch])]    # under another
            if len(own) == 1:
                give(keys[name], own[0])
                channels[name] = own[0]
            else:
                remove.append((obj, name))
        for ch, t in targets.items():
            if ch in made:
                continue
            if me.shape_keys is None:
                obj.shape_key_add(name="Basis", from_mix=False)
                journal.add(lambda obj=obj: obj.shape_key_clear())
                MIO.set_key_positions(me.shape_keys.key_blocks[0], basis)
            kb = obj.shape_key_add(name=m.channel_names[ch], from_mix=False)
            journal.add(lambda obj=obj, name=kb.name: obj.shape_key_remove(obj.data.shape_keys.key_blocks[name]))
            co = basis.copy()
            if len(t.vertex_indices):
                co[t.vertex_indices] += space.directions(t.deltas).astype(np.float32) * space.s
            MIO.set_key_positions(kb, co)
            channels[kb.name] = ch
        obj[CHANNELS] = channels
        journal.add(lambda obj=obj, c=before_channels: obj.__setitem__(CHANNELS, c))

    if m.skin:
        _restore_weights(journal, m)

    had_custom = me.has_custom_normals
    corner = MIO.read(me.corner_normals, "vector", 3) if had_custom else None

    def normals_back(obj=obj, had=had_custom, corner=corner):
        if had:
            obj.data.normals_split_custom_set(corner.tolist())
        elif obj.data.has_custom_normals:
            build._clear_custom_normals(obj)
        obj.data.update()
    journal.add(normals_back)                           # first: refresh_normals clears them before it sets them
    if not build.refresh_normals(obj, src, space, N.head_skin(m.name)):
        raise RuntimeError(f"{obj.name}: its corners aren't its DNA mesh's")
    me.update()


def _off(matrix, length: float, want, want_length: float, tol: float) -> bool:
    """Whether a bone's rest frame is further than `tol` from the wanted one, or turned (TURNED)."""
    have = np.array(matrix)
    return bool(np.abs(have[:3, 3] - want[:3, 3]).max() > tol or np.abs(have[:3, :3] - want[:3, :3]).max() > TURNED
                or abs(length - want_length) > tol)


def _restore_bones(journal, arm, rest: dict, tol: float) -> None:
    """Give the armature's bones the rest frames `rest` ({name: (matrix, length)}) where they have moved further than
    `tol` from them or turned (TURNED); the others stay as they are, and bones it doesn't name too."""
    changed, moved = [], {}
    with _editing(arm):
        for eb in arm.data.edit_bones:
            if eb.name not in rest:
                continue
            m, length = rest[eb.name]
            if _off(eb.matrix, eb.length, m, length, tol):
                was = eb.matrix.copy()
                changed.append((eb.name, was, eb.length))
                eb.length = length
                eb.matrix = Matrix(m.tolist())
                moved[eb.name] = eb.matrix @ was.inverted()
        for eb in arm.data.edit_bones:                  # bones added with Extra Bones go with the joint they hang from
            up = eb.parent if eb.get(rig.PROP_EXTRA) else None
            while up is not None and up.get(rig.PROP_EXTRA):
                up = up.parent
            if up is not None and up.name in moved:
                changed.append((eb.name, eb.matrix.copy(), eb.length))
                eb.matrix = moved[up.name] @ eb.matrix
    if changed:
        journal.add(lambda arm=arm, changed=changed: _put_bones(arm, changed))


def _put_bones(arm, bones) -> None:
    with _editing(arm):
        found = [(arm.data.edit_bones.get(name), m, length) for name, m, length in bones]
        for eb, _m, length in found:            # all first: it also moves the end of the bone it is connected to
            if eb is not None:
                eb.length = length
        for eb, m, _length in found:
            if eb is not None:
                eb.matrix = m


@contextlib.contextmanager
def _editing(arm):
    """The armature in Edit Mode, shown for it (a hidden armature can't enter it), then as it was."""
    vl = bpy.context.view_layer
    prev = vl.objects.active
    hidden = arm.hide_viewport, arm.hide_get(view_layer=vl)
    arm.hide_viewport = False
    arm.hide_set(False, view_layer=vl)
    vl.objects.active = arm
    set_mode(arm, "EDIT")
    try:
        yield
    finally:
        set_mode(arm, "OBJECT")
        vl.objects.active = prev
        arm.hide_viewport = hidden[0]
        arm.hide_set(hidden[1], view_layer=vl)


def _remove_keys(remove) -> None:
    for obj, name in remove:
        keys = obj.data.shape_keys
        kb = keys.key_blocks.get(name) if keys else None
        if kb is not None:
            obj.shape_key_remove(kb)
        channels = dict(obj.get(CHANNELS, {}))
        channels.pop(name, None)
        obj[CHANNELS] = channels
    for obj in {o for o, _ in remove}:                  # nothing left but the Basis: as assembled, no shape keys
        keys = obj.data.shape_keys
        if keys is not None and len(keys.key_blocks) == 1:
            obj.shape_key_clear()
        obj.data.update()


def restore(context, char: Character, version: H.Version, save_first: bool = False) -> str:
    """Put a version back on the character (see the module). Returns what happened, for the status line; raises
    _Refused when it can't, before anything changed, or the error that stopped it, once everything is given back."""
    plans = _plan(char, version)
    rests = _rest(char, plans)
    for a, (rest, tol) in rests.items():
        if (any(pb.constraints.get(rig.CONTROLLED) is not None for pb in a.pose.bones)
                and any(_off(b.matrix_local, b.length, *rest[b.name], tol) for b in a.data.bones if b.name in rest)):
            raise _Refused(f"The joints of {a.name} follow its Body Animation Controls, built for where the joints are "
                           f"now, and this version has them elsewhere: Bake and Remove Controls first, and add them "
                           f"again after")
    shaped = _shaped_hands(char)
    for a in char.armatures:                            # its meshes would be built from the DNA it was started with
        if game_lod.previewing(a):
            game_lod.stop(a)
    saved = unsaved = ""
    if save_first:
        # a DNA file of the character that is gone (deleted, or left behind when the project moved) is what a
        # version is for: there is no state to save first, and the restore goes ahead and says so
        gone = [role for role, part in char.parts.items() if not Path(part.path).is_file()]
        if gone:
            unsaved = f"the {' and '.join(gone)} DNA file of {char.name} is missing"
        else:
            saved = label(save(char, f"Before restoring {version.time or version.id}"))
    # a part the version has as it is now keeps its file: it wasn't changed, and Keep My Edits must not think it was.
    # A part whose file is gone gets the version's
    items = [(p.part.arm, p.part.kind, p.file) for p in plans
             if p.part.kind is not None and not (Path(p.part.path).is_file() and H.same_bytes(p.file, p.part.path))]
    paths = pose_ui.copy_working_copies(items)
    journal, remove = _Journal(), []
    try:
        for p in plans:
            for m in p.meshes:
                _restore_mesh(journal, m, remove)
        for a, (rest, tol) in rests.items():
            _restore_bones(journal, a, rest, tol)
        layers, note = _restore_layers(journal, plans, version)
    except BaseException:
        try:
            journal.undo()
        finally:
            pose_ui.discard(paths)
        raise
    _remove_keys(remove)
    pose_ui.use_working_copies(items, paths)
    _hands_start_again(shaped, any(kind == "body" for _a, kind, _f in items))
    edit_layers.drop(layers)
    for a in char.armatures:
        try:
            rig.update_rig(a, force=True)
        except Exception as exc:                        # noqa: BLE001 - the DNA is restored; the rig says why
            print(f"[mfb] {a.name}: the rig didn't run after the restore: {exc}")
    _refresh_editors(context, char)
    done = f"Restored {label(version)}"
    if note:
        done += f"; {note}"
    if unsaved:
        return f"{done} (the state before it wasn't saved as a version: {unsaved})"
    return f"{done} (the state before it saved as {saved})" if saved else done


def _restore_layers(journal, plans, version: H.Version) -> tuple[list, str]:
    """Give the head's Edit Layers list what the version's head DNA holds (edit_layers.restore)."""
    for p in plans:
        if p.part.role == "head":
            def now(part=p.part):
                try:
                    return _current_dna(part)
                except OSError as exc:      # its file is gone, and the DNA isn't in memory
                    raise _Refused(f"The version was saved without its Edit Layers list, and the head DNA of "
                                   f"{part.arm.name} ({part.path}) can't be read to work it out "
                                   f"({exc.strerror or exc}): put the file back, or remove the layers from the "
                                   f"list first") from exc
            return edit_layers.restore(p.part.arm, journal, version.read_layers(), version.time, now, p.dna)
    return [], ""


def _shaped_hands(char: Character) -> list:
    """[(armature, body mesh, its Basis)] for the bodies Hand Shape keeps the hands' rest on."""
    from . import hand_shape_ui
    return [(o.parent, o, MIO.basis_positions(o.data)) for o in char.meshes("body") if hand_shape_ui.PROP_REST in o]


def _hands_start_again(shaped, body_changed: bool) -> None:
    """Hand Shape's sliders start from the body the version has, at 1: the rest they started from was of the body
    before, and against it the version's hands would look like a sculpt."""
    from . import hand_shape_ui
    for arm, obj, before in shaped:
        if body_changed or not np.array_equal(before, MIO.basis_positions(obj.data)):
            hand_shape_ui.start_again(arm, obj)


def _refresh_editors(context, char: Character) -> None:
    """Rebuild the Pose and Expression Editors' lists when they show this character."""
    pst = context.scene.mfb_pose
    if pst.armature in char.armatures:
        pose_ui.refresh_lists(context)
    est = getattr(context.scene, "mfb_expr", None)
    if est is not None and est.armature in char.armatures:
        from . import expression_ui
        expression_ui._refresh(context)


def save(char: Character, note: str) -> H.Version:
    """Save the character's DNA files as a version."""
    folder = blend_folder()
    if not folder:
        raise _Refused("Save the .blend file first: the versions are kept in a folder next to it")
    files = {}
    for role, part in char.parts.items():
        if not Path(part.path).is_file():
            raise _Refused(f"The {role} DNA of {char.name} ({part.path}) is missing")
        files[role] = part.path
    layers = edit_layers.saved(char.parts["head"].arm) if "head" in char.parts else None
    return H.save(folder, character_id(char, create=True), char.name, note, files, layers=layers)


# --------------------------------------------------------------------------- the list


class MFB_HistoryVersion(bpy.types.PropertyGroup):
    name: StringProperty()          # the version's folder
    note: StringProperty()
    when: StringProperty()
    size: StringProperty()
    problem: StringProperty()


def refresh(context) -> None:
    """Read the chosen character's versions from its folder again."""
    st = _state(context)
    keep = st.versions[st.index].name if 0 <= st.index < len(st.versions) else ""
    st.versions.clear()
    arm = _arm(context)
    char = character(arm) if arm is not None else None
    for v in versions(char) if char is not None else []:
        item = st.versions.add()
        item.name, item.note, item.when, item.problem = v.id, v.note, v.time, v.problem
        item.size = H.size_text(v.size)
    names = [v.name for v in st.versions]
    st.index = names.index(keep) if keep in names else 0


def _on_armature(self, context):
    refresh(context)


def _poll_armature(self, obj):
    return is_character(obj)


class MFB_HistoryState(bpy.types.PropertyGroup):
    armature: PointerProperty(name="Character", type=bpy.types.Object, poll=_poll_armature, update=_on_armature,
                              description="The character whose versions are listed. Empty: the selected one")
    versions: CollectionProperty(type=MFB_HistoryVersion)
    index: IntProperty()
    status: StringProperty()


def _chosen(context) -> tuple[Character | None, H.Version | None]:
    st = _state(context)
    arm = _arm(context)
    char = character(arm) if arm is not None else None
    if char is None or not (0 <= st.index < len(st.versions)):
        return char, None
    want = st.versions[st.index].name
    return char, next((v for v in versions(char) if v.id == want), None)


# --------------------------------------------------------------------------- operators


class _HistoryOp(bpy.types.Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _arm(context) is not None


class MFB_OT_history_save(_HistoryOp):
    """Save the character's head and body DNA as a version, with a note. The versions are kept in a folder next to
    the .blend file"""
    bl_idname = "mfb.history_save"
    bl_label = "Save Version"
    bl_options = {"REGISTER"}       # only writes files: nothing in the scene to undo

    note: StringProperty(name="Note", description="A few words to tell the version by, such as "
                                                  "\"before the jaw changes\"")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        self.layout.prop(self, "note")
        char = character(_arm(context))
        pending = not_in_dna(char) if char else []
        if pending:
            col = self.layout.column(align=True)
            col.label(text="Not in the DNA yet, so not in the version:", icon="ERROR")
            col.label(text=f"  the Basis of {', '.join(pending[:3])}{' ...' if len(pending) > 3 else ''}")

    def execute(self, context):
        char = character(_arm(context))
        try:
            v = save(char, self.note.strip())
        except (_Refused, OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        refresh(context)
        st = _state(context)
        st.index = next((i for i, item in enumerate(st.versions) if item.name == v.id), 0)
        st.status = f"Saved {label(v)} ({H.size_text(v.size)})"
        pending = not_in_dna(char)
        if pending:
            self.report({"WARNING"}, f"{st.status}. Not in it: the Basis of {', '.join(pending)}, not applied yet")
        else:
            self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_history_restore(_HistoryOp):
    """Put the chosen version's DNA back on the character: the neutral, shape keys, skin weights and bones it was
    built with. Your own shape keys, vertex groups, animation and clothes stay. Ctrl+Z takes it back"""
    bl_idname = "mfb.history_restore"
    bl_label = "Restore"

    save_first: BoolProperty(name="Save the current state as a version first", default=True)

    @classmethod
    def poll(cls, context):
        st = _state(context)
        return _arm(context) is not None and 0 <= st.index < len(st.versions)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        char, v = _chosen(context)
        col = self.layout.column(align=True)
        if v is not None:
            col.label(text=f"Restore {label(v)}", icon="RECOVER_LAST")
        col.prop(self, "save_first")
        pending = not_in_dna(char) if char else []
        if pending:
            col.label(text="Not applied yet, and replaced by the restore:", icon="ERROR")
            col.label(text=f"  the Basis of {', '.join(pending[:3])}{' ...' if len(pending) > 3 else ''}")

    def execute(self, context):
        char, v = _chosen(context)
        st = _state(context)
        if v is None:
            self.report({"ERROR"}, "That version is gone: Refresh the list")
            refresh(context)
            return {"CANCELLED"}
        try:
            st.status = restore(context, char, v, self.save_first)
        except (_Refused, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:                        # noqa: BLE001 - given back: say what stopped it
            self.report({"ERROR"}, f"Nothing was restored: {exc}")
            return {"CANCELLED"}
        refresh(context)
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_history_delete(_HistoryOp):
    """Delete the chosen version and its files. This can't be undone"""
    bl_idname = "mfb.history_delete"
    bl_label = "Delete Version"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        st = _state(context)
        return _arm(context) is not None and 0 <= st.index < len(st.versions)

    def invoke(self, context, event):
        _, v = _chosen(context)
        what = label(v) if v else "this version"
        return context.window_manager.invoke_confirm(self, event, title="Delete Version",
                                                     message=f"Delete {what} and its files? This can't be undone",
                                                     confirm_text="Delete")

    def execute(self, context):
        _, v = _chosen(context)
        if v is None:
            refresh(context)
            self.report({"ERROR"}, "That version is gone: Refresh the list")
            return {"CANCELLED"}
        try:
            H.delete(v)
        except OSError as exc:
            self.report({"ERROR"}, f"{label(v)} could not be deleted: {exc}")
            return {"CANCELLED"}
        refresh(context)
        _state(context).status = f"Deleted {label(v)}"
        self.report({"INFO"}, _state(context).status)
        return {"FINISHED"}


class MFB_OT_history_refresh(_HistoryOp):
    """Read the versions from the folder again"""
    bl_idname = "mfb.history_refresh"
    bl_label = "Refresh"
    bl_options = {"REGISTER"}

    def execute(self, context):
        refresh(context)
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel


class MFB_UL_history(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.when or item.name, icon="ERROR" if item.problem else "FILE_BLEND")
        row.label(text=item.note or "-")
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=item.size)


class MFB_PT_history(bpy.types.Panel):
    bl_label = "DNA History"
    bl_idname = "MFB_PT_history"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        st = _state(context)
        layout.prop(st, "armature")
        arm = _arm(context)
        if arm is None:
            layout.label(text="Pick a character, or select one", icon="INFO")
            return
        if st.armature is None:
            layout.label(text=f"Selected: {arm.name}", icon="ARMATURE_DATA")
        if not bpy.data.filepath:
            layout.label(text="Save the .blend file first:", icon="INFO")
            layout.label(text="the versions are kept next to it")
            return
        row = layout.row(align=True)
        row.operator("mfb.history_save", icon="ADD")
        row.operator("mfb.history_refresh", text="", icon="FILE_REFRESH")
        layout.template_list("MFB_UL_history", "", st, "versions", st, "index", rows=4)
        row = layout.row(align=True)
        row.operator("mfb.history_restore", icon="RECOVER_LAST")
        row.operator("mfb.history_delete", text="", icon="TRASH")
        if 0 <= st.index < len(st.versions) and st.versions[st.index].problem:
            layout.label(text=st.versions[st.index].problem, icon="ERROR")
        if st.status:
            layout.label(text=st.status)


# --------------------------------------------------------------------------- registration


@persistent
def _on_change(*_args) -> None:
    """After loading a file, undo or redo: the list is read from the folder, which these don't change."""
    ctx = bpy.context
    if getattr(ctx, "scene", None) is not None and hasattr(ctx.scene, "mfb_history"):
        try:
            refresh(ctx)
        except Exception as exc:                        # noqa: BLE001 - only the list
            print(f"[mfb] DNA History: {exc}")


CLASSES = (MFB_HistoryVersion, MFB_HistoryState, MFB_OT_history_save, MFB_OT_history_restore, MFB_OT_history_delete,
           MFB_OT_history_refresh, MFB_UL_history, MFB_PT_history)
HANDLERS = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_history = PointerProperty(type=MFB_HistoryState)
    for h in HANDLERS:
        if _on_change not in h:
            h.append(_on_change)


def unregister():
    for h in HANDLERS:
        if _on_change in h:
            h.remove(_on_change)
    del bpy.types.Scene.mfb_history
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

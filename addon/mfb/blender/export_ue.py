"""Export to Unreal Engine: DNA files, the character as FBX, and the face animation curves.

Face animation: Unreal's MetaHuman face reads animation curves named after the raw controls
(CTRL_expressions.jawOpen -> CTRL_expressions_jawOpen). Blender 5.3's FBX exporter does not
carry animated shape-key weights reliably, so the curves are baked to a JSON file, and an
Unreal editor script (ue/mfb_import_face_curves.py, written next to it) adds them to an
Animation Sequence. The JSON carries a format name and version, which the script checks.
"""
from __future__ import annotations

import json
import shutil

from dataclasses import dataclass, field
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from ..core.arkit import NAMES as ARKIT_NAMES
from ..core.eye_mouth_fit import owned_colours as eye_mouth_colours
from ..core.fit import owned_colours as fit_colours
from ..core.neck_match import owned_colours as seam_colours
from ..core.hand_contact import owned_colours as hand_contact_colours
from ..core.penetration import owned_colours as penetration_colours
from ..core.stress import owned_colours as stress_colours
from ..dna.reader import read_dna
from ..dna.writer import write_dna
from . import game_lod, rig



def ue_curve_name(raw_name: str) -> str:
    return raw_name.replace(".", "_")


def morph_target_name(mesh_name: str, channel_name: str) -> str:
    """Unreal's RigLogic finds a DNA blend shape's morph target by this name (DNAToSkelMeshMap)."""
    return f"{mesh_name}__{channel_name}"


def shape_dna_path(obj, armature=None) -> str:
    """The DNA file that names a mesh's morph targets: the head or body DNA its rig uses now, for a mesh of that
    part, else the file the mesh was assembled from. "" if it has none.

    An edit that adds a blend shape (Sculpt Expression on an expression without one) adds its channel to the working
    copy of the DNA, which is the file the export writes and Unreal's RigLogic reads the names from: the file the
    mesh was assembled from doesn't have it."""
    from .build import PROP_DNA_PATH, PROP_ROLE
    path = ""
    if armature is not None:
        role = obj.get(PROP_ROLE)
        path = armature.get("mfb_head_dna") if role == "head" else body_dna_path(armature) if role == "body" else ""
    return str(path or obj.get(PROP_DNA_PATH) or "")


def units_to_cm(armature, scene) -> float:
    """Centimetres in a Blender unit of a character: 100 assembled in metres, 1 in centimetres, as its armature
    records (rig.PROP_METRES). The scene's Unit Scale says so only until it changes: a second character assembled in
    the other unit sets it, and so can the user. A rig that doesn't say (assembled before the units were recorded, a
    script's own armature) is taken in the scene's units."""
    if rig.PROP_METRES in armature:
        return 100.0 if armature[rig.PROP_METRES] else 1.0
    return 100.0 * scene.unit_settings.scale_length


def _out_of_edit_mode(objects) -> None:
    """Write what Edit Mode holds to the meshes among `objects` that are in it (they stay in Edit Mode): until it is
    left, a mesh's own data is the mesh from before the edit, and that is what a copy of it would hold."""
    for o in objects:
        if o.type == "MESH" and o.mode == "EDIT":
            o.update_from_editmode()


def _shape_names(obj, cache: dict, armature=None) -> dict[str, str]:
    """{shape key name: Unreal morph target name} for the keys that come from a DNA blend shape, named by the DNA
    the rig uses (shape_dna_path)."""
    from .build import PROP_MESH_INDEX, SHAPE_CHANNELS
    channels = obj.get(SHAPE_CHANNELS)
    path = shape_dna_path(obj, armature)
    if not channels or not path:
        return {}
    if path not in cache:
        try:
            cache[path] = read_dna(path, geometry=False, blend_shapes=False).definition
        except Exception:
            cache[path] = None
    d = cache[path]
    if d is None:
        return {}
    mi = obj.get(PROP_MESH_INDEX, -1)
    mesh_name = d.mesh_names[mi] if 0 <= mi < len(d.mesh_names) else obj.data.name.split(".")[0]
    return {key: morph_target_name(mesh_name, d.blend_shape_channel_names[ch])
            for key, ch in channels.items() if 0 <= ch < len(d.blend_shape_channel_names)}


_ASSEMBLED = {"head", "body", "combined"}   # mfb_role of the armatures the Character Assembler builds


def is_character_rig(obj) -> bool:
    """An armature the Character Assembler built, live rig or not (Face Board or Body Rig off leaves mfb_rig unset)."""
    from .build import PROP_ROLE
    return (obj is not None and obj.type == "ARMATURE"
            and (bool(obj.get(rig.PROP_RIG)) or obj.get(PROP_ROLE) in _ASSEMBLED))


def _armatures(obj) -> list:
    """The mesh's Armature modifiers that deform it: on in the viewport or in renders (as Bind to Body counts them)."""
    return [m for m in obj.modifiers if m.type == "ARMATURE" and (m.show_viewport or m.show_render)]


def _binding(obj, armature, strict: bool = False) -> list:
    """The Armature modifiers the export points at the exported skeleton: those on the rig that deform the mesh.
    Unless strict, a mesh with none of those keeps every one that deforms it with some armature (a script may pass
    a prepared copy of the rig with meshes still bound to the original). Export to Unreal is strict: a mesh
    deformed by another rig, or by none, isn't skinned to this one. export_character_fbx drops the mesh copy's
    other Armature modifiers."""
    active = _armatures(obj)
    on_rig = [m for m in active if m.object == armature]
    if on_rig or strict:
        return on_rig
    return [m for m in active if m.object is not None]


def skinned(obj, armature, strict: bool = False) -> bool:
    """True if the FBX will skin the mesh to the rig: a modifier the export binds uses vertex groups, and some
    vertex has weight in a group named after a bone. Bone envelopes don't go into the FBX."""
    if not any(m.use_vertex_groups for m in _binding(obj, armature, strict)):
        return False
    bones = armature.data.bones
    groups = {vg.index for vg in obj.vertex_groups if vg.name in bones}
    return bool(groups) and any(g.group in groups and g.weight > 0 for v in obj.data.vertices for g in v.groups)


def uses_envelopes(obj, armature, strict: bool = False) -> bool:
    """True if a modifier the export binds deforms the mesh by bone envelopes, which the FBX can't carry."""
    return any(m.use_bone_envelopes for m in _binding(obj, armature, strict))


def _rigs_of(obj) -> set:
    """The assembled rigs that deform a mesh (its parent and its Armature modifiers' objects), or the rig itself."""
    if is_character_rig(obj):
        return {obj}
    if obj.type != "MESH":
        return set()
    found = {m.object for m in _armatures(obj) if is_character_rig(m.object)}
    if is_character_rig(obj.parent):
        found.add(obj.parent)
    return found


def first_rig(scene):
    """The scene's first assembled rig by name, or None: the one Export to Unreal takes when none is named, picked or
    selected. A rig of another scene isn't taken: the export writes this scene's meshes and frames."""
    return next((o for o in sorted(scene.objects, key=lambda o: o.name) if is_character_rig(o)), None)


def export_meshes(armature, scene, selected=None) -> tuple[list, list]:
    """The meshes Export to Unreal writes with a rig, and the selected meshes it leaves out.

    The rig's mesh children, and the meshes of the scene that an Armature modifier (on in the viewport or in
    renders) deforms with the rig (clothes bound to it but parented elsewhere, or not at all), whatever the
    objects' visibility; never the meshes
    the Game LOD preview builds, nor the ARKit copies of the head (arkit.py), nor a child in no scene (deleted, but still in the file: something points at it, such
    as a piece bound to it with Bind to Garment). With selected (a list of objects), only those of them; the selected
    meshes the rig doesn't deform are returned second, so the caller can name them.
    """
    def eligible(o):
        return (o.type == "MESH" and not o.get(game_lod.PROP_BUILT) and rig.PROP_ARKIT not in o
                and bool(o.users_scene))
    meshes = [o for o in armature.children if eligible(o)]
    seen = set(meshes)
    for o in scene.objects:
        if o not in seen and eligible(o) and any(m.object == armature for m in _armatures(o)):
            meshes.append(o)
            seen.add(o)
    if selected is None:
        return meshes, []
    picked = {o for o in selected if o.type == "MESH"}
    return [o for o in meshes if o in picked], sorted((o for o in picked if o not in seen), key=lambda o: o.name)


def body_dna_path(armature) -> str:
    """The rig's body DNA: the one its body rig runs (the Pose Editor's working copy once edited), else the one a
    body or combined skeleton was assembled from. "" if it has none."""
    from .build import PROP_DNA_PATH, PROP_ROLE
    path = armature.get(rig.PROP_BODY_DNA)
    if not path and armature.get(PROP_ROLE) in ("body", "combined"):
        path = armature.get(PROP_DNA_PATH)
    return str(path or "")


def body_joints(armature) -> list[str]:
    """The joints of the character's body DNA, in its order, for a Body Only export.

    Raises ValueError when the rig has no body DNA, the file can't be read, the rig lacks one of its joints,
    or parents one differently.
    """
    path = body_dna_path(armature)
    if not path:
        raise ValueError(f"{armature.name} has no body DNA: Body Only needs a character assembled with a body")
    try:
        d = read_dna(path, geometry=False, blend_shapes=False).definition
    except OSError as exc:
        raise ValueError(f"Can't read {armature.name}'s body DNA {path} ({exc.strerror or exc})") from exc
    bones = armature.data.bones
    missing = [n for n in d.joint_names if n not in bones]
    if missing:
        raise ValueError(f"{armature.name} lacks {len(missing)} joints of its body DNA ({', '.join(missing[:3])})")
    for i, n in enumerate(d.joint_names):
        p = int(d.joint_parents[i])
        want = None if p == i else d.joint_names[p]
        parent = bones[n].parent
        got = parent.name if parent else None
        if got != want:
            raise ValueError(f"In {armature.name}, {n}'s parent is {got}, not {want} as in its body DNA")
    return list(d.joint_names)


def _with_parents(armature, joints) -> set:
    """The joints and every bone above them: what the FBX exporter writes when these are the deform bones."""
    bones = armature.data.bones
    out = set()
    for n in joints:
        b = bones.get(n)
        while b is not None and b.name not in out:
            out.add(b.name)
            b = b.parent
    return out


def lost_weights(obj, armature, joints) -> int:
    """How many vertices of a mesh have weight on the rig's bones, but none on these joints or the bones above
    them (which the export keeps too)."""
    bones, joints = armature.data.bones, _with_parents(armature, joints)
    deform = {vg.index for vg in obj.vertex_groups if vg.name in bones}
    keep = {vg.index for vg in obj.vertex_groups if vg.name in joints}
    count = 0
    for v in obj.data.vertices:
        weighted = [g.group for g in v.groups if g.weight > 0 and g.group in deform]
        if weighted and not any(g in keep for g in weighted):
            count += 1
    return count


def export_character_fbx(path: Path, armature, meshes, joints=None, *, strict: bool = False,
                         keep_names: bool = False) -> dict[str, int]:
    """Write the character as Unreal expects it: data in centimetres, no scale on any node, and the
    armature node named "Armature" (Unreal's FBX importers drop that wrapper, so the DNA's own root
    joint becomes the root bone). Works on temporary copies, so the scene is left untouched.

    A garment packed by Garment Atlas gets its atlas UV map first on the copy: Unreal's materials read the first.

    Shape keys from DNA blend shapes become morph targets named "<mesh>__<channel>", the names
    Unreal's RigLogic looks for. Many are longer than Blender's 63-byte limit, so the copies get
    short placeholder names and the full names are written into the FBX file afterwards.

    The units are the character's own (units_to_cm), whatever the scene's Unit Scale is now. A mesh in Edit Mode is
    written as Edit Mode shows it.

    joints: None writes every bone. A list of joint names (body_joints() for the body skeleton) writes only
    those, with their parents: weights on other bones are left out. Returns {mesh name: vertices that lose all
    their weights that way}, for the meshes the FBX skins that lose any.

    strict: skin each mesh only through its Armature modifiers on this rig (what Export to Unreal does). Without it,
    a mesh with none keeps its other Armature modifiers, pointed at this rig: a script can pass a prepared copy of
    the rig with the meshes still bound to the original.

    keep_names: the meshes keep their own names in the file (the copies' names would end in .001): the scene's meshes
    are renamed while it writes, and get their names back after.

    Scripted exports may rely on this signature and on export_meshes() and body_joints().
    """
    path = Path(path)                      # a script may give a str
    meshes = list(meshes)                    # read twice below: an iterator would be spent by the first pass
    joints = None if joints is None else list(joints)
    lost = {}
    if joints is not None:
        # only meshes the FBX skins: an unskinned one loses its weights with every skeleton
        lost = {m.name: n for m in meshes if skinned(m, armature, strict) and (n := lost_weights(m, armature, joints))}
    from ..core.fbx_names import rename_objects
    dna_cache: dict = {}
    full_names: dict[str, str] = {}
    from mathutils import Matrix

    from .ctx import window_override
    scene = bpy.context.scene
    unit_keep = scene.unit_settings.scale_length
    cm_per_unit = units_to_cm(armature, scene)                       # 100 for metres, 1 for centimetres
    scale = Matrix.Scale(cm_per_unit, 4)
    _out_of_edit_mode(meshes)
    coll = bpy.data.collections.new("_mfb_unreal_export")
    scene.collection.children.link(coll)
    taken = bpy.data.objects.get("Armature")
    if taken is not None:
        taken.name = "Armature_mfb_hold"
    copies, datas, held = [], [], []
    try:
        arm = armature.copy()
        arm.data = armature.data.copy()
        datas.append(arm.data)
        arm.animation_data_clear()
        arm.constraints.clear()                                      # placed below, as the rig stands
        for pb in arm.pose.bones:                                    # rest pose, no live-rig constraints
            for c in list(pb.constraints):
                pb.constraints.remove(c)
            pb.matrix_basis = Matrix()
        arm.data.transform(scale)
        arm_unscaled = Matrix.LocRotScale(armature.matrix_world.translation, armature.matrix_world.to_quaternion(), None)
        arm.matrix_world = Matrix.LocRotScale(armature.matrix_world.translation * cm_per_unit,
                                              armature.matrix_world.to_quaternion(), None)
        arm.name = "Armature"
        for key in list(arm.keys()):
            del arm[key]
        if joints is not None:
            keep = set(joints)
            for b in arm.data.bones:   # the FBX exporter writes deform bones and their parents only
                b.use_deform = b.name in keep
        coll.objects.link(arm)
        copies.append(arm)
        for src in meshes:
            ob = src.copy()
            ob.data = src.data.copy()
            datas.append(ob.data)
            from ..core.layers import owned_colours as layer_colours
            layers = layer_colours(ob.data)                # Layer Check's colours stay in Blender
            if layers is not None:
                ob.data.color_attributes.remove(layers)
            shown = eye_mouth_colours(ob.data)             # the Eyes and Mouth Fit Check's colours stay in Blender
            if shown is not None:
                ob.data.color_attributes.remove(shown)
            if keep_names:
                own = src.name
                src.name = f"{own}_mfb_hold"
                held.append((src, own))
                ob.name = own
            report = penetration_colours(ob.data)          # the Penetration Report's colours stay in Blender
            if report is not None:
                ob.data.color_attributes.remove(report)
            fit = fit_colours(ob.data)
            if fit is not None:                       # the Fit Report's display, not the character's
                ob.data.color_attributes.remove(fit)
            stress = stress_colours(ob.data)
            if stress is not None:                    # the Pose Stress Test's display too
                ob.data.color_attributes.remove(stress)
            seam = seam_colours(ob.data)
            if seam is not None:                      # Neck Seam Match's Check, the same
                ob.data.color_attributes.remove(seam)
            contact = hand_contact_colours(ob.data)   # the Hand Contact Check's too
            if contact is not None:
                ob.data.color_attributes.remove(contact)
            from .garment_atlas import atlas_first
            atlas_first(src, ob.data)                 # a garment packed by Garment Atlas: Unreal reads the first UVs
            ob.animation_data_clear()
            if ob.data.shape_keys:
                ob.data.shape_keys.animation_data_clear()
                names = _shape_names(src, dna_cache, armature)
                for kb in ob.data.shape_keys.key_blocks[1:]:
                    if kb.name in names:
                        placeholder = f"mfbmorph{len(full_names):05d}"
                        full_names[placeholder] = names[kb.name]
                        kb.name = placeholder
                # the file is the character at rest: a slider left on (an ARKit shape), or a clothing corrective the
                # pose plays, would be on by default in it
                resting = set(ARKIT_NAMES) if rig.PROP_ARKIT in src else set(src.get(rig.PROP_CORRECTIVES) or ())
                for kb in ob.data.shape_keys.key_blocks[1:]:
                    if kb.name in resting:
                        kb.value = 0.0
            # bake the object transform, in the rig's space without its scale, as the armature copy is: a mesh fitted
            # to a scaled rig stays on its bones
            try:
                to_rig = armature.matrix_world.inverted()
            except ValueError:   # a rig scaled to nothing: the world transform as is
                to_rig = arm_unscaled.inverted()
            ob.data.transform(arm_unscaled @ to_rig @ src.matrix_world, shape_keys=True)
            ob.data.transform(scale, shape_keys=True)
            ob.parent = arm
            ob.matrix_parent_inverse = arm.matrix_world.inverted()
            ob.matrix_basis = Matrix()
            # the copy keeps only the modifiers _binding() names, pointed at the exported skeleton: the FBX exporter
            # skins a mesh to any Armature modifier on it, on or off
            bound = {m.name for m in _binding(src, armature, strict)}
            for m in list(ob.modifiers):
                if m.type == "ARMATURE":
                    if m.name in bound:
                        m.object = arm
                    else:
                        ob.modifiers.remove(m)
            ob.constraints.clear()             # src.matrix_world, baked above, already holds what they do
            coll.objects.link(ob)
            copies.append(ob)
        bpy.context.view_layer.update()
        # the copies are in centimetres; tell the exporter so (1 unit = 1 cm), so the file's unit is cm
        # and no conversion scale lands on the root bone
        scene.unit_settings.scale_length = 0.01
        with bpy.context.temp_override(**window_override(), selected_objects=copies, active_object=arm):
            done = bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True,
                                            object_types={"ARMATURE", "MESH"},
                                            apply_unit_scale=True, global_scale=1.0,
                                            apply_scale_options="FBX_SCALE_NONE", add_leaf_bones=False,
                                            primary_bone_axis="Y", secondary_bone_axis="X",
                                            use_armature_deform_only=joints is not None, mesh_smooth_type="FACE",
                                            bake_anim=False, use_mesh_modifiers=False)
        if "FINISHED" not in done or not path.is_file():
            raise RuntimeError(f"Blender's FBX exporter didn't write {path.name} ({', '.join(sorted(done))})")
        if full_names:
            rename_objects(path, full_names)
    finally:
        scene.unit_settings.scale_length = unit_keep
        for ob in copies:
            bpy.data.objects.remove(ob)
        for d in datas:
            (bpy.data.armatures if isinstance(d, bpy.types.Armature) else bpy.data.meshes).remove(d)
        bpy.data.collections.remove(coll)
        for src, own in held:
            src.name = own
        if taken is not None:
            taken.name = "Armature"
    return lost


def _rest_action(channels) -> bpy.types.Action:
    """An action holding each of these pose bone channels (data path, index) at its rest value, keyed once."""
    act = bpy.data.actions.new("MFB Rest (temporary)")
    if hasattr(act, "slots"):
        slot = act.slots.new(id_type="OBJECT", name="Armature")
        fcurves = act.layers.new("Rest").strips.new(type="KEYFRAME").channelbag(slot, ensure=True).fcurves
    else:
        fcurves = act.fcurves
    for path, index in channels:
        value = 1.0 if (path.endswith(".rotation_quaternion") and index == 0) or path.endswith(".scale") or \
            (path.endswith(".rotation_axis_angle") and index == 2) else 0.0
        fc = fcurves.new(path, index=index)
        fc.keyframe_points.insert(0.0, value)
    return act


def _placements(armature, frame_start: int, frame_end: int) -> list:
    """Where the armature object stands on each frame, as Blender shows it: its own keys, its parent and its
    constraints. One matrix when it stays put. Leaves another frame current."""
    ad = armature.animation_data
    moves = (armature.parent is not None or bool(armature.constraints)
             or ad is not None and (bool(ad.nla_tracks)
                                    or any(not fc.data_path.startswith("pose.") for fc in ad.drivers)
                                    or any(not fc.data_path.startswith("pose.") for fc in rig.slot_fcurves(
                                        ad.action, getattr(ad, "action_slot", None)) or ())))
    if not moves:
        return [armature.matrix_world.copy()]
    out = []
    with rig.handlers_paused():
        for f in range(frame_start, frame_end + 1):
            bpy.context.scene.frame_set(f)
            out.append(armature.matrix_world.copy())
    first = out[0]
    near = 1e-6 * max(1.0, *(abs(v) for row in first for v in row))
    still = all(abs(a - b) <= near for m in out for ra, rb in zip(m, first) for a, b in zip(ra, rb))
    return out[:1] if still else out


def _move_roots(arm, fcurves, placed, cm_per_unit: float, frame_start: int) -> None:
    """Put the object's own movement (`placed`, a world matrix per frame) on the skeleton's root bones, on top of
    their keys in `fcurves`: the armature copy `arm` stands where the first frame has it. The movement would
    otherwise sit on the node above the skeleton, which isn't one of its bones."""
    from mathutils import Matrix

    def parts(m):
        loc, turn, size = m.decompose()
        return Matrix.LocRotScale(loc * cm_per_unit, turn, None), size
    (first, size), moves = parts(placed[0]), []
    for m in placed:                    # the object's size isn't exported (export_character_fbx): its changes are
        at, now = parts(m)
        grown = Matrix.Diagonal([n / s if s else 1.0 for n, s in zip(now, size)]).to_4x4()
        moves.append(first.inverted() @ at @ grown)
    for pb in [b for b in arm.pose.bones if b.parent is None]:
        base = pb.path_from_id()
        own = [fc for fc in fcurves if fc.data_path.startswith(base + ".")]
        rest = pb.bone.matrix_local
        keys = {(path, i): [] for path, n in (("location", 3), ("rotation_quaternion", 4), ("scale", 3))
                for i in range(n)}
        before = None
        for i, move in enumerate(moves):
            for fc in own:
                name = fc.data_path[len(base) + 1:]
                if not fc.mute and hasattr(pb, name):
                    value = getattr(pb, name)
                    if hasattr(value, "__setitem__"):
                        value[fc.array_index] = fc.evaluate(frame_start + i)
            loc, turn, scale = (rest.inverted() @ move @ rest @ pb.matrix_basis).decompose()
            if before is not None and turn.dot(before) < 0:
                turn = -turn
            before = turn
            for path, values in (("location", loc), ("rotation_quaternion", turn), ("scale", scale)):
                for k, v in enumerate(values):
                    keys[path, k].append(v)
        for fc in own:
            fcurves.remove(fc)
        pb.matrix_basis = Matrix()
        pb.rotation_mode = "QUATERNION"
        for (path, k), values in keys.items():
            fc = fcurves.new(f"{base}.{path}", index=k)
            fc.keyframe_points.add(len(values))
            fc.keyframe_points.foreach_set("co", [c for i, v in enumerate(values) for c in (frame_start + i, v)])
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()


def export_animation_fbx(path: Path, armature, frame_start: int, frame_end: int) -> int:
    """Write the rig's own body animation (its action's bone keys) as an FBX Unreal imports as an Animation
    Sequence: the skeleton only, in centimetres as export_character_fbx writes it, every frame from frame_start to
    frame_end baked. Joints the rigs drive (twist, correctives, the face) are at rest: Unreal's RigLogic works them
    out from the others. An armature moved in Object Mode has that movement on its root bone (_move_roots). Works on a
    copy; the scene is left as it was. Returns the number of frames."""
    from mathutils import Matrix

    from .ctx import window_override
    path = Path(path)
    src = armature.animation_data.action if armature.animation_data else None
    if src is None:
        raise Refused(f"{armature.name} has no animation of its own (an action): nothing was exported")
    scene = bpy.context.scene
    unit_keep = scene.unit_settings.scale_length
    range_keep = scene.frame_start, scene.frame_end, scene.frame_current
    cm_per_unit = units_to_cm(armature, scene)       # the character's own units, as export_character_fbx
    coll = bpy.data.collections.new("_mfb_unreal_export")
    scene.collection.children.link(coll)
    taken = bpy.data.objects.get("Armature")
    if taken is not None:
        taken.name = "Armature_mfb_hold"
    arm = act = None
    made_actions = []
    data = armature.data.copy()
    try:
        placed = _placements(armature, frame_start, frame_end)
        arm = bpy.data.objects.new("Armature", data)
        arm.name = "Armature"
        coll.objects.link(arm)
        bpy.context.view_layer.update()            # an armature has its pose once it is in the scene
        for pb in arm.pose.bones:
            src_pb = armature.pose.bones[pb.name]
            pb.rotation_mode = src_pb.rotation_mode
            pb.matrix_basis = Matrix()
        data.transform(Matrix.Scale(cm_per_unit, 4))
        arm.matrix_world = Matrix.LocRotScale(placed[0].translation * cm_per_unit, placed[0].to_quaternion(), None)
        act = src.copy()
        slot = getattr(armature.animation_data, "action_slot", None)
        own = next((s for s in act.slots if s.identifier == slot.identifier), None) \
            if hasattr(act, "slots") and slot is not None else None
        channels = []
        fcurves = rig.slot_fcurves(act, own)
        for fc in list(fcurves or ()):
            if not fc.data_path.startswith("pose."):   # the object's own keys: _move_roots has them
                fcurves.remove(fc)
        for fc in fcurves or ():
            if fc.data_path.endswith(".location"):     # bone locations go to centimetres with the rest
                for kp in fc.keyframe_points:
                    kp.co.y *= cm_per_unit
                    kp.handle_left.y *= cm_per_unit
                    kp.handle_right.y *= cm_per_unit
                fc.update()
        if len(placed) > 1 and fcurves is not None:
            _move_roots(arm, fcurves, placed, cm_per_unit, frame_start)
        for fc in fcurves or ():
            if fc.data_path.startswith("pose.bones[") and not fc.data_path.endswith('"]'):
                channels.append((fc.data_path, fc.array_index))
        # The FBX exporter writes each bone's default transform (what an importer takes for the rest) as the pose
        # shows on the current frame. The animation plays from an NLA strip that covers Start to End only, over a
        # track that holds the rest pose, and the frame before Start is current while the file is written.
        rest_act = _rest_action(channels)
        made_actions.append(rest_act)
        ad = arm.animation_data_create()
        for a, s, first, last, extrapolation in ((rest_act, None, frame_start, frame_start, "HOLD"),
                                                 (act, own, frame_start, frame_end, "NOTHING")):
            track = ad.nla_tracks.new()
            strip = track.strips.new(a.name, frame_start, a)
            if s is not None and getattr(strip, "action_slot", s) != s:
                strip.action_slot = s
            elif s is None and hasattr(a, "slots") and len(a.slots):
                strip.action_slot = a.slots[0]
            strip.action_frame_start, strip.action_frame_end = first, max(last, first + 1)
            strip.frame_end = frame_start + (max(last, first + 1) - first)
            strip.extrapolation = extrapolation
        scene.unit_settings.scale_length = 0.01
        scene.frame_start, scene.frame_end = frame_start, frame_end
        scene.frame_set(frame_start - 1)
        with rig.handlers_paused(), bpy.context.temp_override(**window_override(), selected_objects=[arm],
                                                               active_object=arm):
            done = bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={"ARMATURE"},
                                            apply_unit_scale=True, global_scale=1.0,
                                            apply_scale_options="FBX_SCALE_NONE", add_leaf_bones=False,
                                            primary_bone_axis="Y", secondary_bone_axis="X", bake_anim=True,
                                            bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                                            bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
                                            bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
        if "FINISHED" not in done or not path.is_file():
            raise RuntimeError(f"Blender's FBX exporter didn't write {path.name} ({', '.join(sorted(done))})")
    finally:
        scene.unit_settings.scale_length = unit_keep
        scene.frame_start, scene.frame_end = range_keep[:2]
        scene.frame_set(range_keep[2])
        if arm is not None:
            bpy.data.objects.remove(arm)
        bpy.data.armatures.remove(data)
        for a in [act, *made_actions]:
            if a is not None:
                bpy.data.actions.remove(a)
        bpy.data.collections.remove(coll)
        if taken is not None:
            taken.name = "Armature"
    return frame_end - frame_start + 1


FACE_CURVES_FORMAT = "mfb_face_curves"   # ue/mfb_import_face_curves.py FORMAT
# Raise it, and the script's VERSION, when the file changes in a way an older script would misread.
FACE_CURVES_VERSION = 1


def bake_face_curves(arm, frame_start: int, frame_end: int) -> dict:
    """Raw face control values on every frame, with Unreal curve names. In Raw Attributes mode they are what the rig
    reads (the face root's attributes, with Blink and Eye Life on top), else what it wrote on the face root."""
    rt = rig.runtime(arm, "head")
    names = [n for n in rt.dna.definition.raw_control_names if n.startswith("CTRL_expressions.")]
    index = {n: i for i, n in enumerate(rt.dna.definition.raw_control_names)}
    root = arm.pose.bones.get(rig.FACE_ROOT)
    scene = bpy.context.scene
    keep = scene.frame_current
    curves = {ue_curve_name(n): [] for n in names}
    for f in range(frame_start, frame_end + 1):
        scene.frame_set(f)
        rig.update_rig(arm, force=True)
        live = None
        if root is not None and arm.get(rig.PROP_DRIVE, "BOARD") == "RAW" and rig.life(arm) is not None:
            live = rig.raw_inputs(arm, rig.runtime(arm, "head"))
        for n in names:
            v = live[index[n]] if live is not None else (root.get(rig.raw_attr_name(n), 0.0) if root else 0.0)
            curves[ue_curve_name(n)].append(round(float(v), 6))
    scene.frame_set(keep)
    fps = scene.render.fps / scene.render.fps_base
    return {"format": FACE_CURVES_FORMAT, "version": FACE_CURVES_VERSION,
            "fps": fps, "frame_start": frame_start, "frame_end": frame_end,
            "times": [round((f - frame_start) / fps, 6) for f in range(frame_start, frame_end + 1)],
            "curves": curves}


UE_SCRIPT = Path(__file__).resolve().parents[1] / "ue" / "mfb_import_face_curves.py"

SKELETONS = (("FULL", "Full", "Every bone of the rig, face joints included"),
             ("BODY", "Body Only", "The joints of the body DNA, for clothes that follow the body in Unreal "
                                   "(metahuman_base_skel)"))


class Refused(Exception):
    """Why Export to Unreal won't export a character. Nothing was written."""


# Windows names no file or folder can have, whatever its extension
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}


def name_problem(name: str) -> str:
    """Why `name` can't name a file or a folder of its own, on Windows too (a separator or ".." would put it
    elsewhere), or ""."""
    if not name.strip():
        return "an empty name"
    if name in (".", "..") or any(c in name for c in '<>:"/\\|?*') or any(ord(c) < 32 for c in name):
        return f"{name!r} can't name a file"
    if name.endswith((".", " ")) or name.split(".")[0].strip().upper() in _RESERVED:
        return f"{name!r} can't name a file on Windows"
    return ""


@dataclass
class Exported:
    """What export_unreal wrote: the folder, the files as the status bar names them (a name can carry a note), the
    warnings, the names of the files themselves, and which DNA files are among them ("head", "body")."""
    directory: Path
    written: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    files: list = field(default_factory=list)
    dnas: list = field(default_factory=list)


def _readable(path, what: str, full: bool = False):
    """The DNA read from `path` (the definition only, unless full), or Refused: `what` can't be read, and why."""
    try:
        return read_dna(path) if full else read_dna(path, geometry=False, blend_shapes=False)
    except OSError as exc:
        raise Refused(f"Can't read {what} {path} ({exc.strerror or exc}): nothing was exported") from exc
    except Exception as exc:   # a file that isn't DNA, or a version the reader doesn't know
        raise Refused(f"Can't read {what} {path} ({type(exc).__name__}: {exc}): nothing was exported") from exc


def body_animation_problem(arm) -> str:
    """Why Body Animation would write something else than what Blender shows: the controls that move the joints over
    their keys, with the button that bakes them; or ""."""
    from . import fingers, keying
    why = keying.controls_problem(arm)
    if not why and fingers.sides(arm):
        why = (f"{arm.name} has Finger Controls, which turn the fingers over their own keys: click Bake to Bones in "
               f"Finger Controls first")
    return why


def face_curves_problem(arm) -> str:
    """Why the face curves would hold one face on every frame, or "": the Pose Editor holds the face rig still."""
    if arm.get(rig.PROP_EDITING) == "head":
        return f"Finish editing the pose in the Pose Editor first: it holds the face of {arm.name} still"
    return ""


def extra_part_meshes(arm, meshes) -> list:
    """The meshes of `meshes` the FBX skins to the rig's extra bones (extra_bones.py): the extra part's."""
    extra = set(rig.extra_bones(arm))
    out = []
    for m in meshes:
        if not extra or not skinned(m, arm, strict=True):
            continue
        groups = {vg.index for vg in m.vertex_groups if vg.name in extra}
        if groups and any(g.group in groups and g.weight > 0 for v in m.data.vertices for g in v.groups):
            out.append(m)
    return out


def lod_split(arm, scene, meshes, selected=None, lod_files: bool = False) -> tuple[list, dict, list]:
    """How LOD Files splits the meshes the export writes: (those of LOD 0, {level: its meshes}, the garment LODs left
    out). With `lod_files`, each mesh goes to its level (a garment LOD's, or a character mesh's), and a selection
    brings the LODs of the selected garments along (garment_lod.py). Without it, everything but the garment LODs stays
    in the one FBX, as before they existed."""
    from . import garment_lod as GL
    if not lod_files:
        return ([m for m in meshes if GL.lod_record(m) is None], {},
                [m for m in meshes if GL.lod_record(m) is not None])
    meshes = list(meshes)
    if selected is not None:
        picked, have = set(selected), set(meshes)
        meshes += [o for o in export_meshes(arm, scene)[0] if o not in have and GL.source_of(o) in picked]
    levels: dict[int, list] = {}
    for m in meshes:
        levels.setdefault(GL.mesh_lod(m), []).append(m)
    return levels.pop(0, []), dict(sorted(levels.items())), []


def export_unreal(context, arm, directory, *, character: bool = True, animation: bool = True, dna: bool = True,
                  selected=None, skeleton: str = "FULL", frame_start: int = -1, frame_end: int = -1,
                  extra_part: bool = True, body_animation: bool = False, lod_files: bool = False) -> Exported:
    """Export to Unreal for one rig, without the status bar: what the operator writes, and its warnings.

    Every check comes before the first file is written, so a refused export (Refused) writes nothing: the frames,
    a baked character, and every DNA file the export reads (the head and body DNA, and the DNA that names each
    mesh's morph targets). selected: None writes every mesh the rig deforms; a list of objects, only those of them
    (Selected Meshes Only). frame_start and frame_end: -1 for the scene's. Batch Export (batch_export.py) runs it
    in a background Blender, for each file. extra_part: the meshes bound to the rig's extra bones (extra_bones.py) go
    in <name>_extra_part.fbx, with the skeleton and the extra bones, and the character FBX leaves them and the extra
    bones out; without it (or with no such mesh) the character FBX holds them, Body Only keeping the extra bones.
    With LOD Files, its lower levels go in <name>_extra_part_LOD<n>.fbx. A selection of only such meshes writes no
    character FBX.
    body_animation: also write the rig's own bone animation as <name>_body_anim.fbx (export_animation_fbx).
    lod_files: write each lower level of detail to <name>_LOD<n>.fbx, for Unreal's LOD Import (lod_split);
    without it, garment LODs are left out.
    """
    from .build import PROP_ROLE, SHAPE_CHANNELS
    warnings = []
    # what Edit Mode holds, not what a mesh had when it was entered: the checks below and the files read the meshes
    _out_of_edit_mode(bpy.data.objects)
    meshes, skipped = export_meshes(arm, context.scene, selected) if character else ([], [])
    meshes, lower, unwritten = lod_split(arm, context.scene, meshes, selected, lod_files) if character else ([], {}, [])
    joints = None
    if character:
        if selected is not None and not meshes and not lower:
            raise Refused(f"No selected mesh is deformed by {arm.name}: nothing was exported")
        if skeleton == "BODY":
            try:
                joints = body_joints(arm)
            except ValueError as exc:
                raise Refused(f"{exc}: nothing was exported") from exc
    extras = rig.extra_bones(arm)
    part = extra_part_meshes(arm, meshes) if character and extra_part else []
    part_joints = None
    part_lower = {}                # the extra part's lower levels of detail
    if character and extra_part and lower:
        from .garment_lod import source_of
        for lod, ms in list(lower.items()):
            weighted = extra_part_meshes(arm, ms)
            part_lower[lod] = [m for m in ms if m in weighted or source_of(m) in part]
            lower[lod] = [m for m in ms if m not in part_lower[lod]]
        lower, part_lower = ({lod: ms for lod, ms in levels.items() if ms} for levels in (lower, part_lower))
    if (lower and not [m for m in meshes if m not in part]) or (part_lower and not part):
        raise Refused("LOD Files needs the LOD 0 meshes too, for Unreal to add the levels to: select the garments "
                      "themselves. Nothing was exported")
    if part:                       # the extra part: its meshes with the skeleton and the extra bones
        part_joints = (joints if joints is not None else [b.name for b in arm.data.bones if b.name not in extras]) \
            + extras
        meshes = [m for m in meshes if m not in part]
        joints = joints if joints is not None else [b.name for b in arm.data.bones if b.name not in extras]
    elif joints is not None:
        joints = joints + extras   # Body Only keeps the bones added to the body
    # without a head mesh in the FBX, the head DNA and the face curves have nothing to drive
    head = not character or any(m.get(PROP_ROLE) == "head" for m in meshes)
    has_head = bool(arm.get("mfb_head_dna"))
    curves = animation and has_head and head
    if head and has_head and (dna or character):
        from .edit_layers import export_warning      # the list says one thing, the working copy another
        waiting = export_warning(arm)
        if waiting:
            warnings.append(waiting)
    if body_animation:
        if rig.baked(arm):
            raise Refused(f"{rig.baked_message(arm)}, or turn Body Animation off: nothing was exported")
        why = body_animation_problem(arm)       # before the action: with controls, the animation can be all on them
        if why:                         # the file would hold the keys under the controls, not what plays
            raise Refused(f"Body Animation: {why}, or turn Body Animation off. Nothing was exported")
        if not (arm.animation_data and arm.animation_data.action):
            raise Refused(f"Body Animation: {arm.name} has no animation of its own (an action): nothing was exported")
    if curves or body_animation:
        scene = context.scene
        fs = frame_start if frame_start >= 0 else scene.frame_start
        fe = frame_end if frame_end >= 0 else scene.frame_end
        if fe < fs:
            raise Refused(f"End frame {fe} is before Start frame {fs}: nothing was exported")
        if curves and rig.baked(arm):   # the curves are the face controls run through the rig, which a bake holds
            raise Refused(f"{rig.baked_message(arm)}, or turn Face Animation Curves off: nothing was exported")
        why = face_curves_problem(arm) if curves else ""
        if why:
            raise Refused(f"{why}, or turn Face Animation Curves off. Nothing was exported")
    # every DNA file the export reads is read before anything is written
    dnas = {}
    if dna:
        for kind in ("head", "body"):
            src = body_dna_path(arm) if kind == "body" else arm.get("mfb_head_dna")
            if src and (kind == "body" or head):
                dnas[kind] = _readable(src, f"{arm.name}'s {kind} DNA", full=True)
    if curves and "head" not in dnas:
        _readable(rig.head_dna_path(arm), f"{arm.name}'s head DNA")      # the face rig runs on it to bake
    if curves and arm.get(rig.PROP_BODY_RIG) and arm.get(rig.PROP_BODY_DNA) and "body" not in dnas:
        _readable(arm[rig.PROP_BODY_DNA], f"{arm.name}'s body DNA")      # and the body rig, frame by frame
    # a DNA that can't be read would leave the morph targets without the names Unreal's RigLogic looks for; the
    # meshes of a character share a few, read once each
    named = {}
    every = [*meshes, *part, *(o for levels in (lower, part_lower) for ms in levels.values() for o in ms)]
    for m in every:
        path = shape_dna_path(m, arm) if m.get(SHAPE_CHANNELS) else ""
        if path:
            named.setdefault(path, m.name)
    for path, mesh in named.items():
        _readable(path, f"the DNA that names {mesh}'s morph targets,")
    name = arm.name.removesuffix("_head_rig").removesuffix("_body_rig").removesuffix("_rig")
    why = name_problem(name)
    if why:
        raise Refused(f"The files are named after {arm.name}, and {why}: rename the rig. Nothing was exported")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written, files = [], []
    for kind, data in dnas.items():
        p = out / f"{name}_{kind}.dna"
        write_dna(data, p)
        written.append(p.name)
        files.append(p.name)
    lost = {}
    if character:
        if meshes or not part:
            p = out / f"{name}.fbx"
            lost = export_character_fbx(p, arm, meshes, joints, strict=True)
            written.append(p.name)
            files.append(p.name)
        else:
            warnings.append(f"{name}.fbx wasn't written: every mesh to export is on extra bones, in "
                            f"{name}_extra_part.fbx")
        for lod, ms in lower.items():
            p = out / f"{name}_LOD{lod}.fbx"
            lost.update(export_character_fbx(p, arm, ms, joints, strict=True))
            written.append(p.name)
            files.append(p.name)
        if part:
            p = out / f"{name}_extra_part.fbx"
            lost.update(export_character_fbx(p, arm, part, part_joints, strict=True))
            written.append(f"{p.name} ({', '.join(m.name for m in part)})")
            files.append(p.name)
            for lod, ms in part_lower.items():
                p = out / f"{name}_extra_part_LOD{lod}.fbx"
                lost.update(export_character_fbx(p, arm, ms, part_joints, strict=True))
                written.append(p.name)
                files.append(p.name)
        from . import hidden_skin
        mask = out / f"{name}{hidden_skin.SUFFIX}"
        masked, why = hidden_skin.export_mask(arm, [*meshes, *part], part_joints or joints, mask,
                                              10.0 * units_to_cm(arm, context.scene))
        if masked:
            written.append(masked)
            files.append(mask.name)
            if why:
                warnings.append(why)
        elif why or mask.exists():
            warnings.append(f"No body mask written: {why or 'no skin is marked as covered'}"
                            + (f". {mask.name} there is from an earlier export: don't use it with this one"
                               if mask.exists() else ""))
        from . import nails
        painted, why = nails.export_textures(arm, meshes, out, name)
        written += painted
        files += painted
        if why:
            warnings.append(why)
    if curves:
        data = bake_face_curves(arm, fs, fe)
        p = out / f"{name}_face_curves.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        shutil.copy(UE_SCRIPT, out / UE_SCRIPT.name)
        written += [p.name, UE_SCRIPT.name]
        files += [p.name, UE_SCRIPT.name]
    if body_animation:
        p = out / f"{name}_body_anim.fbx"
        export_animation_fbx(p, arm, fs, fe)
        written.append(p.name)
        files.append(p.name)
    left = [what for what, on in (("the head DNA", dna), ("the face curves", animation)) if on]
    if has_head and not head and left:
        warnings.append(f"No head mesh in the FBX: {' and '.join(left)} left out, with nothing to drive")
    elif animation and not has_head:
        warnings.append(f"No face curves written: {arm.name} has no head")
    if any(m.get(PROP_ROLE) == "body" for m in meshes):
        alone = [f"LOD {lod}" for lod, ms in lower.items() if not any(m.get(PROP_ROLE) == "body" for m in ms)]
        if alone:
            warnings.append(f"No body mesh in {', '.join(alone)}: assemble the character with those LODs, or export "
                            "the clothes on their own (Selected Meshes Only, Body Only) to give them to the body in "
                            "Unreal")
    if unwritten:
        warnings.append(f"Left out {len(unwritten)} garment LOD{'s' if len(unwritten) > 1 else ''} "
                        f"({', '.join(sorted(m.name for m in unwritten)[:4])}{', ...' if len(unwritten) > 4 else ''}): "
                        "turn on LOD Files to write them to <name>_LOD<n>.fbx")
    bare = [m.name for m in every if not skinned(m, arm, strict=True)]
    if bare:
        warnings.append(f"Written without skin weights (no Armature modifier on {arm.name} using vertex "
                        f"groups, or no weight on its bones): {', '.join(bare)}")
    envelopes = [m.name for m in every if uses_envelopes(m, arm, strict=True)]
    if envelopes:
        warnings.append(f"Bone envelopes don't go into the FBX, only vertex group weights: {', '.join(envelopes)}")
    if skipped:
        warnings.append(f"Left out, not deformed by {arm.name}: {', '.join(o.name for o in skipped)}")
    if lost:
        detail = ", ".join(f"{n} ({c})" for n, c in lost.items())
        warnings.append(f"Vertices left without weights on the body skeleton: {detail}")
    return Exported(out, written, warnings, files, list(dnas))


class MFB_OT_export_unreal(bpy.types.Operator):
    """Export the DNA files, the character FBX and the face animation curves for Unreal Engine"""
    bl_idname = "mfb.export_unreal"
    bl_label = "Export to Unreal"
    bl_options = {"REGISTER"}

    directory: StringProperty(subtype="DIR_PATH")
    armature: StringProperty()
    character: BoolProperty(name="Character FBX", default=True)
    animation: BoolProperty(
        name="Face Animation Curves", default=True,
        description="Bake the face animation to <name>_face_curves.json, and copy mfb_import_face_curves.py, "
                    "the Unreal Editor script that adds it to an Animation Sequence")
    dna: BoolProperty(name="DNA Files", default=True)
    body_animation: BoolProperty(
        name="Body Animation",
        description="Write the rig's own bone animation as <name>_body_anim.fbx, to import in Unreal as an "
                    "Animation Sequence of the character's skeleton (the Start to End frames)")
    selected_only: BoolProperty(
        name="Selected Meshes Only",
        description="Write only the selected meshes the rig deforms in the character FBX. With no head mesh "
                    "among them, the head DNA and the face curves are left out")
    skeleton: EnumProperty(name="Skeleton", items=SKELETONS, default="FULL")
    extra_part: BoolProperty(
        name="Extra Bones Part", default=True,
        description="Write the meshes bound to extra bones (Extra Bones) as <name>_extra_part.fbx, with the skeleton "
                    "and those bones, for a component of its own in Unreal; the character FBX leaves them out")
    lod_files: BoolProperty(
        name="LOD Files",
        description="Write each lower level of detail (garment LODs, and the character's LOD meshes) to "
                    "<name>_LOD<n>.fbx, for LOD Import in Unreal's Skeletal Mesh Editor; <name>.fbx keeps LOD 0. "
                    "Off: garment LODs are left out")
    # -1: the scene's start or end; the minimum, so no other negative value stands for it
    frame_start: IntProperty(name="Start", default=-1, min=-1)
    frame_end: IntProperty(name="End", default=-1, min=-1)

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def _rig(self, selected):
        """The rig named, else the one the selection belongs to (Selected Meshes Only), else the one picked in the
        panel's Character, else the scene's first by name. Returns (rig, error)."""
        arm = bpy.data.objects.get(self.armature) if self.armature else None
        if arm is not None:
            return arm, ""
        if self.selected_only and self.character:
            rigs = set().union(set(), *(_rigs_of(o) for o in selected))
            if len(rigs) > 1:
                names = ", ".join(sorted(o.name for o in rigs))
                return None, f"The selection belongs to several characters ({names}): select one character's meshes"
            if rigs:
                return rigs.pop(), ""
        from .unreal_check import picked
        return picked(bpy.context) or first_rig(bpy.context.scene), ""

    def execute(self, context):
        # the context's selection, so a script can pass its own with temp_override(selected_objects=...)
        selected = list(context.selected_objects or []) if self.selected_only else None
        arm, error = self._rig(selected or [])
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        if arm is None:
            self.report({"ERROR"}, "No assembled character found")
            return {"CANCELLED"}
        try:
            done = export_unreal(context, arm, bpy.path.abspath(self.directory), character=self.character,
                                 animation=self.animation, dna=self.dna, selected=selected, skeleton=self.skeleton,
                                 frame_start=self.frame_start, frame_end=self.frame_end, extra_part=self.extra_part,
                                 body_animation=self.body_animation, lod_files=self.lod_files)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except (OSError, RuntimeError) as exc:   # a file that can't be written, an exporter that fails
            self.report({"ERROR"}, f"The export stopped ({exc}): the files it wrote before that are in "
                                   f"{bpy.path.abspath(self.directory)}")
            return {"CANCELLED"}
        for warning in done.warnings:
            self.report({"WARNING"}, warning)
        from . import unreal_check          # the same check as the panel's, with this export's settings
        found = unreal_check.at_export(self, context, arm, selected, done.dnas)
        if found:
            self.report({"WARNING"}, found)
        if not done.written:              # what was asked has nothing to write for this character
            self.report({"WARNING"}, f"Nothing was written to {done.directory}")
        else:
            self.report({"INFO"}, f"Wrote {', '.join(done.written)} to {done.directory}")
        return {"FINISHED"}


class MFB_PT_export(bpy.types.Panel):
    bl_label = "Export to Unreal"
    bl_idname = "MFB_PT_export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.label(text="Writes DNA, character FBX (cm), face")
        layout.label(text="curves (JSON) and an Unreal import script.")
        from . import unreal_check
        layout.prop(context.scene.mfb_unreal_check, "armature")
        layout.operator("mfb.export_unreal", icon="EXPORT").armature = ""     # the rig as _rig finds it
        row = layout.row(align=True)
        row.operator("mfb.import_animation", icon="IMPORT")
        row.operator("mfb.save_unreal_scripts", text="", icon="SCRIPT")
        unreal_check.draw(layout, context)


CLASSES = (MFB_OT_export_unreal, MFB_PT_export)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

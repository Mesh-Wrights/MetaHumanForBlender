"""ARKit Face Shapes (Export for Other Apps panel): a copy of a character's head with the 52 ARKit shape keys, each
made by the character's own face rig, and its export as FBX for engines and apps that don't run RigLogic.

Make ARKit Shapes reads the head's working DNA (the Expression Editor's and Pose Editor's edits included), makes the
shapes at the chosen LOD (core/arkit.py) and builds one mesh object per head mesh of that LOD (head, teeth, eyes,
eyelashes; the see-through helper meshes with Helper Meshes on), in a collection of its own. Each copy is parented to
the armature and skinned to it, with the weights of the face joints given to the head (core.arkit.face_joint_owner):
the copy follows the neck and the head, and its face moves by its shape keys alone. The face rig leaves the copies
alone (rig.face_meshes), and Export to Unreal doesn't write them (export_ue.export_meshes).

Export ARKit FBX writes the copies, and with With Body the character's visible body and clothes, with the skeleton
less its face joints, through export_ue.export_character_fbx (centimetres, the rig at rest, the scene unchanged).
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty

from . import meshio as MIO
from ..core import arkit as A
from . import build, export_ue, pose_ui, rig

PROP_ARKIT = rig.PROP_ARKIT           # mesh object: the armature whose head it copies with the ARKit shapes
PROP_ARKIT_LOD = "mfb_arkit_lod"      # mesh object: the LOD its shapes were made at
PROP_ARKIT_MESH = "mfb_arkit_mesh"    # mesh object: the DNA mesh it copies
LICENCE_NOTE = "Use under the MetaHuman licence terms that apply to you."


class Refused(Exception):
    """Why the shapes can't be made, or the copy can't be exported. Nothing was changed or written."""


def is_head_rig(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and bool(obj.get("mfb_head_dna"))


def copies(arm, scene) -> list:
    """The ARKit copies of this character's head in the scene, by name."""
    return sorted((o for o in scene.objects if o.type == "MESH" and o.get(PROP_ARKIT) == arm), key=lambda o: o.name)


def _rig_poll(self, obj) -> bool:
    """The head rigs of the scene Character is on."""
    return is_head_rig(obj) and obj.name in self.id_data.objects


def picked_rig(context):
    """The character the panel's tools take: Character, else the active object's (the rig, a mesh of it, or one of
    its ARKit copies), else the scene's first head rig by name. None when the scene has none."""
    scene = context.scene
    arm = scene.mfb_arkit.armature
    if is_head_rig(arm) and arm.name in scene.objects:
        return arm
    active = context.active_object
    for o in (active, getattr(active, "parent", None), active.get(PROP_ARKIT) if active is not None else None):
        if is_head_rig(o) and o.name in scene.objects:
            return o
    return next((o for o in sorted(scene.objects, key=lambda o: o.name) if is_head_rig(o)), None)


def _materials_by_part(arm) -> dict:
    """The character's head meshes by part (head, teeth, eyeLeft, ...): where a copy takes its materials from."""
    out = {}
    for o in sorted(arm.children, key=lambda o: o.name):
        if o.type == "MESH" and build.PROP_MESH_INDEX in o and o.get(build.PROP_ROLE) != "body" \
                and PROP_ARKIT not in o:
            out.setdefault(o.data.name.split("_lod")[0], o)
    return out


def _skin(obj, mesh, owner, joint_names) -> None:
    """Vertex groups of the DNA mesh's weights, each face joint's given to its owner (core.arkit.face_joint_owner)."""
    by_joint: dict[int, list[tuple[int, float]]] = {}
    for v, merged in enumerate(A.merged_weights(mesh, owner)):
        for j, w in merged.items():
            by_joint.setdefault(j, []).append((v, w))
    for j in sorted(by_joint):
        vg = obj.vertex_groups.new(name=joint_names[j])
        for v, w in by_joint[j]:
            vg.add((v,), w, "REPLACE")


def make(context, arm, lod: int, helpers: bool = False) -> tuple[list, list]:
    """Build the ARKit copies of the character's head at `lod`. Returns (the copies, warnings). Raises Refused, with
    nothing changed, when it can't."""
    scene = context.scene
    if not is_head_rig(arm):
        raise Refused("Pick a character with a head (an armature the Character Assembler built)")
    if arm.get(rig.PROP_EDITING) == "head":
        raise Refused("Finish editing the pose in the Pose Editor first")
    made = copies(arm, scene)
    if made:
        raise Refused(f"{arm.name} has ARKit shapes already ({made[0].name}"
                      f"{f' and {len(made) - 1} more' if len(made) > 1 else ''}): delete them to make them again")
    try:
        dna = pose_ui.working_dna(arm, "head")
    except Exception as exc:   # missing, unreadable, or not a DNA file
        raise Refused(f"Can't read {arm.name}'s head DNA {rig.head_dna_path(arm)} ({exc})") from exc
    if not 0 <= lod < dna.descriptor.lod_count:
        raise Refused(f"{arm.name}'s head has LODs 0 to {dna.descriptor.lod_count - 1}: set LOD to one of them")
    meshes = A.lod_meshes(dna, lod, helpers)
    wm = context.window_manager
    wm.progress_begin(0, len(A.NAMES))
    try:
        shapes = A.make_shapes(dna, lod, meshes, progress=lambda done, _total: wm.progress_update(done))
    except A.ARKitError as exc:
        raise Refused(str(exc)) from exc
    finally:
        wm.progress_end()
    warnings = []
    missing = A.missing_controls(dna.definition.raw_control_names)
    if missing:
        warnings.append(f"{arm.name}'s head DNA lacks {len(missing)} face controls the shapes use "
                        f"({', '.join(missing[:3])}{', ...' if len(missing) > 3 else ''}): they were left out")
    d = dna.definition
    space = rig.character_space(arm, dna)
    owner = A.face_joint_owner(d.joint_names, d.joint_parents)
    parts = _materials_by_part(arm)
    coll = bpy.data.collections.new(f"{arm.name} ARKit")
    scene.collection.children.link(coll)
    out, flat = [], []
    for mi in meshes:
        name = d.mesh_names[mi]
        obj = build.build_mesh(dna, space, mi, coll, None, build.BuildOptions(blend_shapes=False, skin=False))
        part = name.split("_lod")[0]
        obj.name = f"{arm.name}_arkit_{part}"
        obj.data.name = f"arkit_{name}"
        for key in (build.PROP_MESH_INDEX, build.PROP_DNA_PATH):
            del obj[key]
        obj[PROP_ARKIT] = arm
        obj[PROP_ARKIT_LOD] = int(lod)
        obj[PROP_ARKIT_MESH] = name
        obj.parent = arm                    # its points are in the armature's space already
        _skin(obj, dna.meshes[mi], owner, d.joint_names)
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        src = parts.get(part)
        if src is not None:
            for mat in src.data.materials:
                obj.data.materials.append(mat)
        basis = space.points(shapes[mi]["neutral"]).astype(np.float32)
        MIO.set_positions(obj.data, basis)
        obj.shape_key_add(name="Basis", from_mix=False)
        moved = False
        for shape in A.NAMES:
            delta = space.directions(shapes[mi][shape]) * space.s
            key = obj.shape_key_add(name=shape, from_mix=False)
            key.value = 0.0                 # the copy at rest; Blender may give a new key 1
            MIO.set_key_positions(key, basis + delta.astype(np.float32))
            moved = moved or float(np.abs(delta).max(initial=0.0)) > 0.0
        obj.data.shape_keys.use_relative = True
        obj.data.update()
        if not moved:
            flat.append(obj.name)
        out.append(obj)
    if flat:
        warnings.append(f"No ARKit shape moves {', '.join(flat)} at LOD {lod}")
    return out, warnings


def body_meshes(arm, scene) -> list:
    """What With Body adds: the visible meshes the rig deforms that aren't head meshes (the body and the clothes)."""
    meshes, _ = export_ue.export_meshes(arm, scene)
    return [o for o in meshes if o.get(build.PROP_ROLE) != "head" and o.visible_get()]


def export(context, arm, path, with_body: bool = True) -> tuple[list, list]:
    """Write the character's ARKit copies (and with_body, its body and clothes) to an FBX file. Returns (the meshes
    written, warnings). Raises Refused, with nothing written, when it can't."""
    scene = context.scene
    if not is_head_rig(arm):
        raise Refused("Pick a character with a head (an armature the Character Assembler built)")
    heads = copies(arm, scene)
    if not heads:
        raise Refused(f"{arm.name} has no ARKit shapes: click Make ARKit Shapes first. Nothing was exported")
    path = Path(path)
    if path.suffix.lower() != ".fbx":
        raise Refused(f"{path.name or 'The file'} isn't an .fbx file: nothing was exported")
    why = export_ue.name_problem(path.stem)
    if why:
        raise Refused(f"The file name is {why}: nothing was exported")
    warnings = []
    body = body_meshes(arm, scene) if with_body else []
    if with_body and not body:
        warnings.append(f"No body written: {arm.name} deforms no visible mesh but the head (a character "
                        f"assembled with Combine Skeletons off has its body on another armature)")
    joints = [b.name for b in arm.data.bones if not b.name.startswith(A.FACE_PREFIX)]
    path.parent.mkdir(parents=True, exist_ok=True)
    meshes = [*heads, *body]
    lost = export_ue.export_character_fbx(path, arm, meshes, joints, strict=True, keep_names=True)
    if lost:
        warnings.append("Vertices left without weights on the skeleton without its face joints: "
                        + ", ".join(f"{n} ({c})" for n, c in lost.items()))
    bare = [m.name for m in meshes if not export_ue.skinned(m, arm, strict=True)]
    if bare:
        warnings.append(f"Written without skin weights: {', '.join(bare)}")
    return meshes, warnings


# --------------------------------------------------------------------------- operators and panel


class MFB_ArkitSettings(bpy.types.PropertyGroup):
    armature: PointerProperty(
        type=bpy.types.Object, name="Character", poll=_rig_poll,
        description="The character whose head gets the ARKit shapes. Empty: the active object's character, else "
                    "the scene's first by name")
    lod: IntProperty(
        name="LOD", default=0, min=0, max=7,
        description="The head's level of detail the copy is made at: 0 has the most vertices and the face's blend "
                    "shapes, higher ones are lighter and move by the face joints only")
    helpers: BoolProperty(
        name="Helper Meshes", default=False,
        description="Copy the see-through meshes too (saliva, eye shell, eye edge, cartilage), which only shade "
                    "the face in Unreal")


class MFB_OT_arkit_make(bpy.types.Operator):
    """Make a copy of the character's head with the 52 ARKit shape keys, each posed by its face rig"""
    bl_idname = "mfb.arkit_make"
    bl_label = "Make ARKit Shapes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = context.scene.mfb_arkit
        arm = picked_rig(context)
        if arm is None:
            self.report({"ERROR"}, "No character with a head in this scene: assemble one first")
            return {"CANCELLED"}
        try:
            made, warnings = make(context, arm, st.lod, st.helpers)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for w in warnings:
            self.report({"WARNING"}, w)
        self.report({"INFO"}, f"Made {len(A.NAMES)} ARKit shapes on {len(made)} meshes of {arm.name} at LOD "
                              f"{st.lod}: check them with their sliders (Object Data Properties > Shape Keys)")
        return {"FINISHED"}


class MFB_OT_arkit_export(bpy.types.Operator):
    """Export the ARKit copy of the head as FBX, with its shape keys, for other apps and engines"""
    bl_idname = "mfb.arkit_export"
    bl_label = "Export ARKit FBX"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})
    with_body: BoolProperty(
        name="With Body", default=True,
        description="Write the character's visible body and clothes too, on the same skeleton")

    def invoke(self, context, event):
        arm = picked_rig(context)
        if not self.filepath:
            stem = arm.name.removesuffix("_rig") if arm is not None else "character"
            self.filepath = f"{stem}_arkit.fbx"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        arm = picked_rig(context)
        if arm is None:
            self.report({"ERROR"}, "No character with a head in this scene: assemble one first")
            return {"CANCELLED"}
        path = bpy.path.abspath(self.filepath)
        try:
            meshes, warnings = export(context, arm, path, self.with_body)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except (OSError, RuntimeError) as exc:   # a file that can't be written, an exporter that fails
            self.report({"ERROR"}, f"The export stopped ({exc})")
            return {"CANCELLED"}
        for w in warnings:
            self.report({"WARNING"}, w)
        self.report({"INFO"}, f"Wrote {Path(path).name} ({len(meshes)} meshes)")
        return {"FINISHED"}


class MFB_PT_arkit(bpy.types.Panel):
    bl_label = "Export for Other Apps"
    bl_idname = "MFB_PT_arkit"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        st = context.scene.mfb_arkit
        col = layout.column(align=True)
        col.label(text="A copy of the head with the 52 ARKit")
        col.label(text="shapes, for apps that don't run RigLogic.")
        layout.prop(st, "armature")
        row = layout.row(align=True)
        row.prop(st, "lod")
        row.prop(st, "helpers", toggle=True)
        arm = picked_rig(context)
        made = copies(arm, context.scene) if arm is not None else []
        layout.operator("mfb.arkit_make", icon="SHAPEKEY_DATA")
        if made:
            lods = sorted({int(o.get(PROP_ARKIT_LOD, 0)) for o in made})
            layout.label(text=f"{arm.name}: {len(made)} meshes, LOD {', '.join(map(str, lods))}", icon="CHECKMARK")
        sub = layout.row()
        sub.enabled = bool(made)
        sub.operator("mfb.arkit_export", icon="EXPORT").filepath = ""
        col = layout.column(align=True)
        col.label(text="Use under the MetaHuman licence", icon="INFO")
        col.label(text="terms that apply to you.", icon="BLANK1")


CLASSES = (MFB_ArkitSettings, MFB_OT_arkit_make, MFB_OT_arkit_export, MFB_PT_arkit)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_arkit = PointerProperty(type=MFB_ArkitSettings)


def unregister():
    del bpy.types.Scene.mfb_arkit
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

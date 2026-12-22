"""Groom Binding Kit: with Binding on, Export Groom also writes what Unreal's Groom Binding needs, next to the groom.

  - `<name>_binding.json`: the kit the Unreal script reads (core/groom_binding.py);
  - `<name>_binding_source.fbx`, for a groom made on another head or body than the character's in Unreal: the mesh it
    was made on, at its current shape, in centimetres, skinned to a one-bone skeleton so it imports as a skeletal
    mesh (Unreal's binding takes only a skeletal mesh as its source);
  - `mfb_make_groom_binding.py` (ue/), which makes the binding in Unreal.

It also checks that the strand roots sit on the mesh the hair was made on: Unreal ties each root to the nearest
triangle, so roots far from it float or bind to the wrong place. The settings live on the scene
(`scene.mfb_groom_binding`) and show in the Binding sub-panel of the Groom Exporter.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from mathutils.bvhtree import BVHTree

from ..blender import meshio as MIO
from ..core import groom_binding as core
from . import export as gexport

UE_SCRIPT = Path(__file__).resolve().parents[1] / "ue" / core.SCRIPT
TARGETS = (("FACE", "Face", "The groom attaches to the character's face skeletal mesh (scalp hair, brows, beard)"),
           ("BODY", "Body", "The groom attaches to the character's body skeletal mesh (body hair)"))


def _is_mesh(_self, obj):
    return obj.type == "MESH"


class MFB_GroomBindingSettings(bpy.types.PropertyGroup):
    enabled: BoolProperty(
        name="Binding", default=False,
        description="Export Groom also writes what Unreal's Groom Binding needs, next to the groom, and the script "
                    "mfb_make_groom_binding.py that makes the binding in Unreal")
    target: EnumProperty(name="Attach To", items=TARGETS, default="FACE")
    transfer: BoolProperty(
        name="Made on Another Mesh", default=False,
        description="Tick when the character in Unreal has another head (or body) shape than the mesh the hair was "
                    "made on. The mesh is written as <name>_binding_source.fbx and becomes the binding's source: "
                    "Unreal moves the hair to the character's shape through the shared UVs. Leave it off when the "
                    "groom was made on this character")
    mesh: PointerProperty(
        type=bpy.types.Object, poll=_is_mesh, name="Made On",
        description="The mesh the hair was made on. Empty: the hair's surface mesh, else the character's head (Face) "
                    "or body (Body)")
    attribute: StringProperty(
        name="Binding Attribute",
        description="Optional. A vertex attribute of the face or body skeletal mesh in Unreal: the groom binds only "
                    "to triangles where it is above 0 (the scalp, say). Leave empty to bind to the whole mesh")


def settings(context) -> MFB_GroomBindingSettings:
    return context.scene.mfb_groom_binding


def _role(b) -> str:
    return "head" if b.target == "FACE" else "body"


def made_on(context, b, entries) -> tuple:
    """(the mesh the groom was made on, "") or (None, why not). Made On if set; else the one surface mesh of the
    hair; else, for hair without a surface, the scene's one assembled head (Face) or body (Body)."""
    if b.mesh is not None:
        return b.mesh, ""
    surfaces = {e.obj.data.surface for e in entries if e.obj is not None and e.obj.type == "CURVES"}
    surfaces = sorted((s for s in surfaces if s is not None and s.type == "MESH"), key=lambda o: o.name)
    if len(surfaces) == 1:
        return surfaces[0], ""
    if len(surfaces) > 1:
        return None, f"The hair grows on several meshes ({', '.join(o.name for o in surfaces)}): pick one in Made On"
    from ..blender.bind import character_mesh
    from ..blender.export_ue import is_character_rig
    found = {character_mesh(o, _role(b)) for o in context.scene.objects if is_character_rig(o)} - {None}
    if len(found) == 1:
        return found.pop(), ""
    what = "several characters" if found else f"no assembled {_role(b)}"
    return None, f"The hair has no surface mesh and the scene has {what}: pick the mesh it was made on in Made On"


def _rest(entries) -> bool:
    """Whether the groom is written at rest: hair that moves with the character's skin is, whatever its pose."""
    return gexport.follows_skin([e.obj for e in entries])


def _world_mesh(obj, depsgraph, rest: bool = False) -> bpy.types.Mesh:
    """A new mesh: `obj` as it shows (modifiers, shape keys and pose applied), or with `rest` as it was made (none of
    them), in world space."""
    if rest:
        me = bpy.data.meshes.new_from_object(obj)
        MIO.set_positions(me, MIO.basis_positions(obj.data))
        me.transform(obj.matrix_world)
        me.update()
        return me
    ev = obj.evaluated_get(depsgraph)
    me = bpy.data.meshes.new_from_object(ev, depsgraph=depsgraph)
    me.transform(ev.matrix_world)
    return me


def roots_world(entries, depsgraph) -> np.ndarray:
    """The first point of every strand of the hair objects, in world space (scene units), as they show."""
    out = []
    for e in entries:
        if e.obj is None or e.obj.type != "CURVES":
            continue
        ev = e.obj.evaluated_get(depsgraph)
        c = ev.data
        n = len(c.curves)
        if not n:
            continue
        offsets = np.zeros(n + 1, np.int32)
        c.curve_offset_data.foreach_get("value", offsets)
        pos = np.zeros(len(c.points) * 3, np.float32)
        c.position_data.foreach_get("vector", pos)
        pos = pos.reshape(-1, 3)[offsets[:-1]].astype(np.float64)
        mw = np.array(ev.matrix_world, dtype=np.float64)
        out.append(pos @ mw[:3, :3].T + mw[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def root_distances(mesh_obj, entries, depsgraph, rest: bool = False) -> np.ndarray:
    """Each strand root's distance to the mesh as it shows (or at rest), in scene units (inf where none is found)."""
    roots = roots_world(entries, depsgraph)
    me = _world_mesh(mesh_obj, depsgraph, rest)
    try:
        if not len(me.polygons):
            return np.full(len(roots), np.inf)
        tree = BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
    finally:
        bpy.data.meshes.remove(me)
    out = np.full(len(roots), np.inf)
    for i, p in enumerate(roots):
        hit = tree.find_nearest(p)
        if hit[0] is not None:
            out[i] = hit[3]
    return out


def write_source_fbx(context, mesh_obj, path: Path, rest: bool = False) -> None:
    """Write `mesh_obj` as it shows, or at rest as the groom of attached hair is, in world space and centimetres,
    skinned to a one-bone skeleton (bone "root"), with Export to Unreal's FBX settings, so the mesh lands where the
    groom does and imports as a skeletal mesh."""
    from ..blender.ctx import set_mode
    from ..blender.export_ue import export_character_fbx
    me = _world_mesh(mesh_obj, context.evaluated_depsgraph_get(), rest)
    arm_data = bpy.data.armatures.new("mfb_binding_skeleton")
    arm = bpy.data.objects.new("mfb_binding_skeleton", arm_data)
    ob = bpy.data.objects.new(path.stem[:63], me)
    view_layer = context.view_layer
    prev_active = view_layer.objects.active
    prev_sel = [o for o in view_layer.objects if o.select_get()]
    context.scene.collection.objects.link(arm)
    try:
        view_layer.objects.active = arm
        set_mode(arm, "EDIT")
        bone = arm_data.edit_bones.new("root")
        bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.1, 0.0)
        set_mode(arm, "OBJECT")
        ob.vertex_groups.clear()
        ob.vertex_groups.new(name="root").add(range(len(me.vertices)), 1.0, "REPLACE")
        ob.modifiers.new("Armature", "ARMATURE").object = arm
        export_character_fbx(path, arm, [ob], strict=True)
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        bpy.data.objects.remove(arm)
        bpy.data.armatures.remove(arm_data)
        for o in prev_sel:
            if o.name in view_layer.objects:
                o.select_set(True)
        view_layer.objects.active = prev_active if prev_active and prev_active.name in view_layer.objects else None


def check_kit(context, b, entries) -> tuple:
    """Everything the kit needs, before a file is written: (made-on mesh or None, warnings). ValueError: why the kit
    can't be written."""
    why = core.attribute_problem(b.attribute)
    if why:
        raise ValueError(why[0].upper() + why[1:])
    mesh, why = made_on(context, b, entries)
    if mesh is None and b.transfer:
        raise ValueError(why)
    if b.transfer and context.mode != "OBJECT":
        raise ValueError("Writing the mesh the groom was made on needs Object Mode")
    warnings = []
    if mesh is not None:
        unit = context.scene.unit_settings.scale_length or 1.0
        rest = _rest(entries)
        with gexport.as_made([e.obj for e in entries]):
            gaps = root_distances(mesh, entries, context.evaluated_depsgraph_get(), rest)
        far, total, worst = core.root_report(gaps * unit)
        note = core.root_message(mesh.name, far, total, worst)
        if note:
            warnings.append(note)
    return mesh, warnings


def write_kit(context, b, entries, abc_path) -> tuple:
    """Write the kit next to the groom `abc_path`: (the file names written, warnings). ValueError: nothing written."""
    abc_path = Path(abc_path)
    mesh, warnings = check_kit(context, b, entries)
    stem = abc_path.stem
    kit = core.make_kit(stem, b.target.lower(), b.transfer, b.attribute)
    names = core.kit_names(stem, b.transfer)
    out = abc_path.parent
    written = []
    if b.transfer:
        write_source_fbx(context, mesh, out / names["source"], _rest(entries))
        written.append(names["source"])
    (out / names["kit"]).write_text(json.dumps(kit, indent=1), encoding="utf-8")
    shutil.copy(UE_SCRIPT, out / names["script"])
    written += [names["kit"], names["script"]]
    return written, warnings


def after_export(op, context, entries, abc_path) -> None:
    """Export Groom's step for the kit, once the groom is written: writes it when Binding is on and reports."""
    b = settings(context)
    if not b.enabled:
        return
    try:
        written, warnings = write_kit(context, b, entries, abc_path)
    except (ValueError, RuntimeError, OSError) as exc:
        op.report({"WARNING"}, f"The groom was exported, but not its binding kit: {exc}")
        return
    for w in warnings:
        op.report({"WARNING"}, w)
    op.report({"INFO"}, f"Binding kit: {', '.join(written)}")


class MFB_PT_groom_binding(bpy.types.Panel):
    bl_label = "Binding"
    bl_idname = "MFB_PT_groom_binding"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.prop(settings(context), "enabled", text="")

    def draw(self, context):
        b = settings(context)
        layout = self.layout
        layout.active = b.enabled
        layout.row().prop(b, "target", expand=True)
        word = "Head" if b.target == "FACE" else "Body"
        layout.prop(b, "transfer", text=f"Made on Another {word}")
        layout.prop(b, "mesh")
        if b.mesh is None:
            from .ui import entries_from_settings
            mesh, why = made_on(context, b, entries_from_settings(context.scene.mfb_groom))
            if mesh is not None:
                layout.label(text=f"Made on {mesh.name}", icon="INFO")
            elif b.transfer:
                layout.label(text="Pick the mesh the hair was made on", icon="ERROR")
        layout.prop(b, "attribute")


CLASSES = (MFB_GroomBindingSettings, MFB_PT_groom_binding)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_groom_binding = PointerProperty(type=MFB_GroomBindingSettings)


def unregister():
    del bpy.types.Scene.mfb_groom_binding
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

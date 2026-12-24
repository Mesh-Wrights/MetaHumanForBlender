"""Extra Bones: chains of bones of your own on an assembled character (ears, horns, a tail, a ponytail).

Add Bones puts a chain on a joint of the rig, as a preset sets it out or as you set it; a pair (ears, horns) gets
a chain on each side. Bind to Extra Bones skins the selected meshes to a chain: each vertex takes weights by how far
along the chain it lies, the part before the chain's start on its parent joint. Drive Bone lets a face expression
turn a bone (ears that drop when the character frowns). Remove Bones takes a chain off again, its weights going to
its parent joint.

The bones carry rig.PROP_EXTRA (the chain's name), are never in the DNA files (which are written from the DNA,
not from the armature) and RigLogic leaves them alone (it poses its own joints only). Export to Unreal writes them
with the meshes bound to them as an extra part (export_ue.py), and keeps them in a Body Only skeleton.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Vector

from . import bind as BD
from . import rig
from ..core import extra_bones as E
from .ctx import set_mode

PROP_EXTRA = rig.PROP_EXTRA
COLLECTION = "Extra Bones"                  # the bone collection the chains go in
AXES = (("0", "X", "Turn about the bone's X axis"), ("1", "Y", "Turn about the bone's Y axis (along it)"),
        ("2", "Z", "Turn about the bone's Z axis"))
SIDES = ("l", "r")


class Refused(Exception):
    """Why an Extra Bones operator won't run. Nothing was changed."""


def units_per_metre(arm) -> float:
    return 1.0 if rig.assembled_in_metres(arm) else 100.0


def chains(arm) -> dict[str, dict[str, list[str]]]:
    """{chain: {side ("", "l" or "r"): its bones from the root}} for the extra bones of the rig."""
    out: dict[str, dict[str, list[str]]] = {}
    for b in arm.data.bones:
        name = b.get(PROP_EXTRA)
        if not name:
            continue
        side = b.name.rsplit("_", 1)[-1] if b.name.endswith(("_l", "_r")) and b.name.count("_") >= 2 else ""
        out.setdefault(str(name), {}).setdefault(side, []).append(b.name)
    for sides in out.values():
        for bones in sides.values():
            bones.sort()
    return out


def chain_parent(arm, bones: list[str]) -> str:
    first = arm.data.bones.get(bones[0])
    return first.parent.name if first is not None and first.parent is not None else ""


def bound_meshes(arm, names) -> list:
    """The meshes deformed by `arm` with weight in a group of one of `names`."""
    names = set(names)
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm
                                                            for m in o.modifiers)):
            continue
        groups = {vg.index for vg in o.vertex_groups if vg.name in names}
        if groups and any(g.group in groups and g.weight > 0 for v in o.data.vertices for g in v.groups):
            out.append(o)
    return out


def drives(arm, names=None) -> list[tuple[str, int, str, float]]:
    """(bone, axis, expression, degrees at 1) of each Drive Bone driver on the rig's extra bones (of `names`)."""
    ad = arm.animation_data
    out = []
    extra = set(rig.extra_bones(arm)) if names is None else set(names)
    for fc in ad.drivers if ad else ():
        bone, _, rest = fc.data_path.partition('"].')
        bone = bone.removeprefix('pose.bones["')
        if rest != "rotation_euler" or bone not in extra or len(fc.driver.variables) != 1:
            continue
        t = fc.driver.variables[0].targets[0]
        prefix = f'pose.bones["{rig.FACE_ROOT}"]["'
        if not t.data_path.startswith(prefix):
            continue
        attr = t.data_path[len(prefix):-2]
        try:
            degrees = math.degrees(float(fc.driver.expression.split("*")[-1]))
        except ValueError:
            degrees = 0.0
        out.append((bone, fc.array_index, attr, degrees))
    return out


def _rig(context, name: str):
    arm = BD._pick_rig(context, name)
    if arm is None:
        raise Refused(f"No character named {name}" if name else
                      "No character to add bones to: assemble one with a body, or select its rig")
    return arm


def _no_edit(arm) -> str:
    """Why the rig's bones can't be added or removed now, or "": that is done in Edit Mode, which a rig outside the
    view layer or disabled in viewports can't enter (one hidden with the eye can). Asking whether it shows comes
    first: it brings the view layer's list up to date right after a collection was excluded."""
    layer = bpy.context.view_layer
    if not arm.visible_get(view_layer=layer) and layer.objects.get(arm.name) != arm:
        return (f"{arm.name} isn't in the view layer, so its bones can't be changed: include its collection (its "
                "checkbox in the Outliner)")
    if arm.hide_viewport:
        return (f"{arm.name} is disabled in viewports, so its bones can't be changed: turn off Disable in Viewports "
                "(its monitor icon in the Outliner)")
    return ""


def _expression_names(arm) -> list[str]:
    """The face's expressions a bone can follow: the raw attributes on the face root (CTRL_expressions_*)."""
    root = arm.pose.bones.get(rig.FACE_ROOT) if arm.pose else None
    if root is None or not arm.get("mfb_head_dna"):
        return []
    rt = rig.runtime(arm, "head")
    return [a for a, raw in zip(rt.raw_attrs, rt.dna.definition.raw_control_names)
            if raw.startswith("CTRL_expressions.") and a in root]


# --------------------------------------------------------------------------- add

def add_chain(arm, name: str, parent: str, points_by_side: dict[str, np.ndarray]) -> list[str]:
    """Add a chain of bones to `arm` under the joint `parent`: for each side ("" for one chain, "l" and "r" for a
    pair), bones along its points (armature space). Returns the new bones. Raises Refused, changing nothing."""
    why = E.name_problem(name)
    if why:
        raise Refused(why)
    if parent not in arm.data.bones:
        raise Refused(f"{arm.name} has no joint {parent} to add the bones to")
    if name in chains(arm):
        raise Refused(f"{arm.name} has a chain named {name} already: remove it first, or choose another name")
    names = {side: E.bone_names(name, len(pts) - 1, side) for side, pts in points_by_side.items()}
    taken = [n for ns in names.values() for n in ns if n in arm.data.bones]
    if taken:
        raise Refused(f"{arm.name} has a bone named {taken[0]} already: choose another name")
    if rig.baked(arm):
        raise Refused(f"{rig.baked_message(arm)} before adding bones")
    why = _no_edit(arm)
    if why:
        raise Refused(why)
    vl = bpy.context.view_layer
    prev, prev_mode = vl.objects.active, arm.mode
    vl.objects.active = arm
    set_mode(arm, "EDIT")
    try:
        ebs = arm.data.edit_bones
        for side, pts in points_by_side.items():
            up = ebs[parent]
            for i, bn in enumerate(names[side]):
                eb = ebs.new(bn)
                eb.head, eb.tail = Vector(pts[i]), Vector(pts[i + 1])
                eb.roll = 0.0
                eb.parent = up
                eb.use_connect = i > 0
                eb.use_deform = True
                eb[PROP_EXTRA] = name
                up = eb
    finally:
        set_mode(arm, "OBJECT")
        vl.objects.active = prev
    coll = arm.data.collections.get(COLLECTION) or arm.data.collections.new(COLLECTION)
    made = [n for ns in names.values() for n in ns]
    for n in made:
        coll.assign(arm.data.bones[n])
        pb = arm.pose.bones[n]
        pb.rotation_mode = "XYZ"
    if prev_mode != "OBJECT" and prev == arm:
        set_mode(arm, prev_mode)
    return made


def _preset_update(self, context):
    p = E.PRESETS.get(self.preset)
    if p is None:
        return
    self.chain_name, self.parent, self.count, self.length = p.name, p.parent, p.count, p.length
    self.offset, self.direction, self.curl, self.towards, self.pair = p.offset, p.direction, p.curl, p.towards, \
        p.pair


class MFB_OT_add_extra_bones(bpy.types.Operator):
    """Add a chain of bones of your own to the character (ears, horns, a tail, a ponytail): they stay out of the DNA
    files, and Export to Unreal writes them with the meshes bound to them"""
    bl_idname = "mfb.add_extra_bones"
    bl_label = "Add Bones"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty()
    preset: EnumProperty(name="Preset", items=[(k, p.label, f"A chain set out for {p.label.lower()}")
                                               for k, p in E.PRESETS.items()] + [("CUSTOM", "Custom", "")],
                         default="TAIL", update=_preset_update)
    chain_name: StringProperty(name="Name", default="tail",
                               description="The bones are named <name>_01, <name>_02 ... (with _l and _r for a pair)")
    parent: StringProperty(name="Attach To", default="pelvis", description="The joint the chain hangs from")
    count: IntProperty(name="Bones", default=6, min=1, max=32)
    length: FloatProperty(name="Length (m)", default=0.9, min=0.001, soft_max=3.0)
    offset: FloatVectorProperty(name="Start (m)", size=3, default=(0.0, 0.12, 0.02),
                                description="Where the chain starts, from its joint (X: the character's left, "
                                            "Y: back, Z: up)")
    at_cursor: BoolProperty(name="Start at 3D Cursor", description="Start the chain at the 3D cursor instead")
    direction: FloatVectorProperty(name="Direction", size=3, default=(0.0, 1.0, -0.3))
    curl: FloatProperty(name="Curl (°)", default=35.0, soft_min=-180.0, soft_max=180.0,
                        description="How far the chain bends over its length")
    towards: FloatVectorProperty(name="Bend Toward", size=3, default=(0.0, 0.0, -1.0))
    pair: BoolProperty(name="Pair", description="A chain on each side, the right one mirroring the left")

    def invoke(self, context, event):
        _preset_update(self, context)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "preset")
        layout.prop(self, "chain_name")
        arm = BD._pick_rig(context, self.armature)
        if arm is not None:
            layout.prop_search(self, "parent", arm.data, "bones")
        else:
            layout.prop(self, "parent")
        row = layout.row(align=True)
        row.prop(self, "count")
        row.prop(self, "length")
        layout.prop(self, "at_cursor")
        col = layout.column()
        col.enabled = not self.at_cursor
        col.prop(self, "offset")
        layout.prop(self, "direction")
        row = layout.row(align=True)
        row.prop(self, "curl")
        layout.prop(self, "towards")
        layout.prop(self, "pair")

    def _from_preset(self) -> None:
        """A script's call names a preset: what it doesn't set itself comes from the preset."""
        p = E.PRESETS.get(self.preset)
        if p is None:
            return
        for prop, value in (("chain_name", p.name), ("parent", p.parent), ("count", p.count),
                            ("length", p.length), ("offset", p.offset), ("direction", p.direction),
                            ("curl", p.curl), ("towards", p.towards), ("pair", p.pair)):
            if not self.properties.is_property_set(prop):
                setattr(self, prop, value)

    def execute(self, context):
        self._from_preset()
        try:
            arm = _rig(context, self.armature)
            u = units_per_metre(arm)
            if self.parent not in arm.data.bones:
                raise Refused(f"{arm.name} has no joint {self.parent} to add the bones to")
            if self.at_cursor:
                start = np.array(arm.matrix_world.inverted() @ context.scene.cursor.location, np.float64)
            else:
                start = np.array(arm.data.bones[self.parent].head_local, np.float64) + np.array(self.offset) * u
            try:
                pts = E.chain_points(start, self.direction, self.length * u, self.count, self.curl, self.towards)
            except ValueError as exc:
                raise Refused(str(exc)) from None
            if self.pair:
                if pts[0][0] < 0:                    # the left side is +X
                    pts = E.mirror(pts)
                by_side = {"l": pts, "r": E.mirror(pts)}
            else:
                by_side = {"": pts}
            made = add_chain(arm, self.chain_name, self.parent, by_side)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {len(made)} bones to {arm.name}: {', '.join(made)}")
        return {"FINISHED"}


# --------------------------------------------------------------------------- bind

def bind_chain(arm, chain: str, targets: list, blend: float = 1.0) -> int:
    """Skin `targets` to the chain: weights along it (on each side of a pair, by the side of the character a vertex
    is on), the part before its start on its parent joint. Other weights on the rig's bones are replaced. Returns the
    vertices bound. Raises Refused, changing nothing."""
    sides = chains(arm).get(chain)
    if not sides:
        raise Refused(f"{arm.name} has no chain of extra bones named {chain}")
    if not targets:
        raise Refused("Select the meshes to bind to the bones")
    names = [b.name for b in arm.data.bones]
    for obj in targets:
        why = BD._refusal(obj, set(names))
        if why:
            raise Refused(why)
    try:
        inv = np.array(arm.matrix_world.inverted(), np.float64)
    except ValueError:
        raise Refused(f"{arm.name} has a scale of zero: fix its transform first") from None
    index = {n: i for i, n in enumerate(names)}
    bones = arm.data.bones
    results = []
    for obj in targets:
        world = BD._world_points(obj, shaped=True)
        local = world @ inv[:3, :3].T + inv[:3, 3]
        rows_all, joints_all, weights_all = [], [], []
        if set(sides) == {"l", "r"}:
            pick = {"l": local[:, 0] >= 0.0, "r": local[:, 0] < 0.0}
        else:
            pick = {side: np.ones(len(local), bool) for side in sides}
        for side, chain_bones in sides.items():
            at = np.flatnonzero(pick.get(side, np.zeros(len(local), bool)))
            if not len(at):
                continue
            pts = np.array([bones[b].head_local for b in chain_bones] + [bones[chain_bones[-1]].tail_local])
            w = E.chain_weights(local[at], pts, blend)
            cols = [index[chain_parent(arm, chain_bones)]] + [index[b] for b in chain_bones]
            r, c = np.nonzero(w > 1e-6)
            rows_all.append(at[r])
            joints_all.append(np.array(cols)[c])
            weights_all.append(w[r, c])
        results.append((obj, np.concatenate(rows_all), np.concatenate(joints_all), np.concatenate(weights_all)))
    count = 0
    for obj, rows, joints, weights in results:
        BD._write_groups(obj, names, rows, joints, weights)
        BD._attach(obj, arm, arm.matrix_world.inverted())
        if BD.PROP_GARMENT in obj:
            del obj[BD.PROP_GARMENT]
        count += len(obj.data.vertices)
    return count


def _chain_items(self, context):
    arm = BD._pick_rig(context, self.armature)
    names = sorted(chains(arm)) if arm is not None else []
    _chain_items.cache = [(n, n, "") for n in names] or [("", "(no chains)", "")]
    return _chain_items.cache


class MFB_OT_bind_extra_bones(bpy.types.Operator):
    """Skin the selected meshes (a tail, ears, horns) to a chain of extra bones: by how far along the chain each
    vertex is, the part before its start on the joint it hangs from"""
    bl_idname = "mfb.bind_extra_bones"
    bl_label = "Bind to Extra Bones"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty()
    chain: StringProperty(name="Chain")
    blend: FloatProperty(name="Blend", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                         description="How smoothly the weight passes from bone to bone: 0 gives each vertex to one "
                                     "bone (rigid pieces, such as horns)")

    @classmethod
    def poll(cls, context):                          # as Bind to Body: a mesh in Edit Mode can't take weights
        return context.mode == "OBJECT"

    def execute(self, context):
        try:
            arm = _rig(context, self.armature)
            targets, _ = BD._targets(context.selected_objects or [])
            count = bind_chain(arm, self.chain, targets, self.blend)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Bound {count} vertices of {len(targets)} mesh{'es' if len(targets) > 1 else ''} "
                              f"to {self.chain}")
        return {"FINISHED"}


# --------------------------------------------------------------------------- drive

def drive_bone(arm, bone: str, expression: str, axis: int, degrees: float) -> str:
    """Turn an extra bone about `axis` by `degrees` at the expression's full value (its raw attribute on the face
    root, as the face rig sets it from the Face Board, or as keyed in Raw Attributes). Returns the attribute.
    Raises Refused."""
    if bone not in rig.extra_bones(arm):
        raise Refused(f"{bone} isn't an extra bone of {arm.name}: only bones added with Add Bones can be driven")
    attr = expression.removeprefix("CTRL_expressions_").removeprefix("CTRL_expressions.")
    known = _expression_names(arm)
    if not known:
        raise Refused(f"{arm.name} has no face rig: assemble it with a head to drive bones by expressions")
    if attr not in known:
        raise Refused(f"{arm.name}'s face has no expression {expression}")
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    pb.driver_remove("rotation_euler", axis)
    fc = pb.driver_add("rotation_euler", axis)
    d = fc.driver
    d.type = "SCRIPTED"
    v = d.variables.new()
    v.name, v.type = "v", "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = arm
    v.targets[0].data_path = f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]'
    d.expression = f"v * {math.radians(degrees)!r}"
    for m in list(fc.modifiers):
        fc.modifiers.remove(m)
    return attr


def _expression_search(self, context, edit_text):
    arm = BD._pick_rig(context, self.armature)
    names = _expression_names(arm) if arm is not None else []
    text = edit_text.lower()
    return [n for n in names if text in n.lower()]


class MFB_OT_drive_extra_bone(bpy.types.Operator):
    """Let a face expression turn an extra bone, such as ears that drop when the character frowns"""
    bl_idname = "mfb.drive_extra_bone"
    bl_label = "Drive Bone"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty()
    bone: StringProperty(name="Bone")
    expression: StringProperty(name="Expression", search=_expression_search,
                               description="The expression (its raw attribute, e.g. browDownL) that turns the bone")
    axis: EnumProperty(name="Axis", items=AXES, default="0")
    degrees: FloatProperty(name="Turn (°)", default=30.0, soft_min=-180.0, soft_max=180.0,
                           description="How far the bone turns when the expression is at its full value")

    def invoke(self, context, event):
        pb = context.active_pose_bone
        if not self.bone and pb is not None and pb.bone.get(PROP_EXTRA):
            self.bone = pb.name
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        arm = BD._pick_rig(context, self.armature)
        if arm is not None:
            layout.prop_search(self, "bone", arm.data, "bones")
        else:
            layout.prop(self, "bone")
        layout.prop(self, "expression")
        layout.prop(self, "axis", expand=True)
        layout.prop(self, "degrees")

    def execute(self, context):
        try:
            arm = _rig(context, self.armature)
            attr = drive_bone(arm, self.bone, self.expression, int(self.axis), self.degrees)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{self.bone} turns {self.degrees:g}° about {AXES[int(self.axis)][1]} with {attr}")
        return {"FINISHED"}


class MFB_OT_undrive_extra_bone(bpy.types.Operator):
    """Stop the expression turning this bone"""
    bl_idname = "mfb.undrive_extra_bone"
    bl_label = "Remove Drive"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty()
    bone: StringProperty()
    axis: IntProperty(min=0, max=2)

    def execute(self, context):
        arm = BD._pick_rig(context, self.armature)
        pb = arm.pose.bones.get(self.bone) if arm is not None else None
        if pb is None or not pb.driver_remove("rotation_euler", self.axis):
            self.report({"ERROR"}, f"No drive on {self.bone}")
            return {"CANCELLED"}
        pb.rotation_euler[self.axis] = 0.0
        return {"FINISHED"}


# --------------------------------------------------------------------------- remove

def remove_chain(arm, chain: str) -> tuple[list[str], list[str]]:
    """Take a chain off the rig: its bones, their drives and keys; the weights of meshes bound to it go to the joint
    it hangs from. Returns (the bones removed, the meshes whose weights moved). Raises Refused, changing nothing."""
    sides = chains(arm).get(chain)
    if not sides:
        raise Refused(f"{arm.name} has no chain of extra bones named {chain}")
    if rig.baked(arm):
        raise Refused(f"{rig.baked_message(arm)} before removing bones")
    why = _no_edit(arm)                              # the bones go last, in Edit Mode: nothing may change before that
    if why:
        raise Refused(why)
    bones = [b for bs in sides.values() for b in bs]
    parents = {b: chain_parent(arm, bs) for bs in sides.values() for b in bs}
    meshes = bound_meshes(arm, bones)
    editing = [o.name for o in meshes if o.mode == "EDIT"]
    if editing:                                      # its weights can't be moved there
        raise Refused(f"{editing[0]} is bound to {chain} and is in Edit Mode: go back to Object Mode first")
    for o in meshes:                                 # each vertex's weight on the chain goes to its parent joint
        idx = {vg.index: vg.name for vg in o.vertex_groups if vg.name in parents}
        moved: dict[str, dict[int, float]] = {}
        for v in o.data.vertices:
            for g in v.groups:
                if g.group in idx and g.weight > 0:
                    to = moved.setdefault(parents[idx[g.group]], {})
                    to[v.index] = to.get(v.index, 0.0) + g.weight
        for parent, weights in moved.items():
            vg = o.vertex_groups.get(parent) or o.vertex_groups.new(name=parent)
            for i, w in weights.items():
                vg.add((i,), w, "ADD")
        for name in idx.values():
            o.vertex_groups.remove(o.vertex_groups[name])
    ad = arm.animation_data
    paths = tuple(f'pose.bones["{b}"]' for b in bones)
    for fc in list(ad.drivers) if ad else ():
        if fc.data_path.startswith(paths):
            ad.drivers.remove(fc)
    act = ad.action if ad else None
    if act is not None:
        for fc in list(rig.slot_fcurves(act, getattr(ad, "action_slot", None)) or []):
            if fc.data_path.startswith(paths):
                rig.slot_fcurves(act, getattr(ad, "action_slot", None)).remove(fc)
    vl = bpy.context.view_layer
    prev, prev_mode = vl.objects.active, arm.mode
    vl.objects.active = arm
    set_mode(arm, "EDIT")
    try:
        ebs = arm.data.edit_bones
        for b in reversed(bones):
            eb = ebs.get(b)
            if eb is not None:
                ebs.remove(eb)
    finally:
        set_mode(arm, "OBJECT")
        vl.objects.active = prev
    coll = arm.data.collections.get(COLLECTION)
    if coll is not None and not coll.bones:
        arm.data.collections.remove(coll)
    if prev_mode != "OBJECT" and prev == arm:
        set_mode(arm, prev_mode)
    return bones, [o.name for o in meshes]


class MFB_OT_remove_extra_bones(bpy.types.Operator):
    """Remove this chain of extra bones: the meshes bound to it follow the joint it hangs from"""
    bl_idname = "mfb.remove_extra_bones"
    bl_label = "Remove Bones"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty()
    chain: StringProperty()

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        try:
            arm = _rig(context, self.armature)
            bones, meshes = remove_chain(arm, self.chain)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Removed {len(bones)} bones" + (f"; {', '.join(meshes)} follow "
                                                                f"{self.chain}'s joint now" if meshes else ""))
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel

class MFB_PT_extra_bones(bpy.types.Panel):
    bl_label = "Extra Bones"
    bl_idname = "MFB_PT_extra_bones"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Bones of your own: ears, horns, a tail.")
        col.label(text="They stay out of the DNA files.")
        arm = BD._pick_rig(context, "")
        if arm is None:
            layout.label(text="Assemble a character with a body first", icon="INFO")
            return
        layout.operator_menu_enum(MFB_OT_add_extra_bones.bl_idname, "preset", text="Add Bones", icon="BONE_DATA")
        found = chains(arm)
        selected = sum(1 for o in context.selected_objects if o.type == "MESH" and not BD._is_character_mesh(o))
        all_drives = drives(arm)
        for name, sides in sorted(found.items()):
            box = layout.box()
            bones = [b for bs in sides.values() for b in bs]
            row = box.row(align=True)
            row.label(text=f"{name}: {len(bones)} bones on {chain_parent(arm, next(iter(sides.values())))}",
                      icon="BONE_DATA")
            row.operator(MFB_OT_remove_extra_bones.bl_idname, text="", icon="X").chain = name
            row = box.row(align=True)
            row.enabled = bool(selected)
            row.operator(MFB_OT_bind_extra_bones.bl_idname, text="Bind Selected", icon="MOD_ARMATURE").chain = name
            op = row.operator(MFB_OT_drive_extra_bone.bl_idname, text="Drive", icon="DRIVER")
            op.bone = bones[0]
            for bone, axis, attr, degrees in all_drives:
                if bone in bones:
                    r = box.row(align=True)
                    r.label(text=f"{bone} {AXES[axis][1]}: {attr} {degrees:g}°", icon="DRIVER_TRANSFORM")
                    u = r.operator(MFB_OT_undrive_extra_bone.bl_idname, text="", icon="X")
                    u.bone, u.axis = bone, axis


CLASSES = (MFB_OT_add_extra_bones, MFB_OT_bind_extra_bones, MFB_OT_drive_extra_bone, MFB_OT_undrive_extra_bone,
           MFB_OT_remove_extra_bones, MFB_PT_extra_bones)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

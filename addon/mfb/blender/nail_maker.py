"""Nail Maker (Character Assembler): nail meshes on the fingers and toes, shaped and as long as asked.

Make Nails measures each nail bed on the character's own LOD 0 body at rest (its Basis, its skin weights on the
finger and toe joints, the rig's joints at rest; core.nail_maker says how), so it works on any MetaHuman body without a
list of vertices. The fingernails and the toenails are one object each, `<rig> Fingernails` and `<rig> Toenails`,
parented to the rig with an Armature modifier, every nail weighted fully to its digit's last joint (`index_03_l`,
`bigtoe_02_l`...): it never stretches. They get the `MFB Nails` material and their own UVs (the same layout on every
nail), and go out with Export to Unreal as any mesh bound to the rig does, Body Only and Selected Meshes Only included.

Making them again replaces the nails of that object (found by `PROP` on the rig's children) with new ones, and keeps the
object, its materials and its modifiers. Every nail is made before anything changes, so a refusal changes nothing.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, StringProperty

from ..core import nail_maker as NM
from . import bind, export_ue, garment_atlas
from . import meshio as MIO
from . import penetration as PB

PROP = "mfb_nail_maker"         # on a nails object: what made it ({"digits": "FINGERS" or "TOES", the settings})
MATERIAL = "MFB Nails"
UV_NAME = "UVMap"
SHARP_DEGREES = 50.0            # the rim's edges are sharp, the top and underside smooth
NAMES = {"FINGERS": "Fingernails", "TOES": "Toenails"}

Refused = PB.Refused


def _has_body(obj) -> bool:
    return export_ue.is_character_rig(obj) and PB._lod0([obj], "body")[0] is not None


def pick_rig(context, name: str = ""):
    """The rig named `name` with an assembled body; else the active object if it is one (or a mesh of one); else the
    scene's only one."""
    if name:
        obj = context.scene.objects.get(name)
        return obj if obj is not None and _has_body(obj) else None
    active = context.active_object
    for obj in (active, active.parent if active is not None else None):
        if obj is not None and _has_body(obj):
            return obj
    rigs = [o for o in context.scene.objects if o.type == "ARMATURE" and _has_body(o)]
    return rigs[0] if len(rigs) == 1 else None


def nails_of(arm, which: str):
    """The rig's nails object of `which` ("FINGERS" or "TOES") that Make Nails made, or None."""
    for o in arm.children:
        rec = o.get(PROP)
        if o.type == "MESH" and hasattr(rec, "get") and rec.get("digits") == which:
            return o
    return None


def _weights(obj, names) -> dict:
    """{group name: (V,) weights} for those of `names` the object has a vertex group of, in one pass."""
    index = {obj.vertex_groups[n].index: n for n in names if n in obj.vertex_groups}
    out = {n: np.zeros(len(obj.data.vertices)) for n in index.values()}
    for v in obj.data.vertices:
        for g in v.groups:
            n = index.get(g.group)
            if n is not None:
                out[n][v.index] = g.weight
    return out


def make(context, arm, which: str, settings: NM.Settings) -> tuple[dict, list[str]]:
    """{"FINGERS" or "TOES": [Nail]} for the digits asked for (`which`: FINGERS, TOES or BOTH), in world space, and
    the keys of the digits whose bed wasn't found. Raises Refused, changing nothing."""
    body, why = PB._lod0([arm], "body")
    if body is None:
        raise Refused(why or f"{arm.name} holds no LOD 0 body mesh: assemble the character with its body at LOD 0")
    fingers, toes = which in ("FINGERS", "BOTH"), which in ("TOES", "BOTH")
    bones = arm.data.bones
    missing = NM.needed([b.name for b in bones], fingers, toes)
    if missing:
        raise Refused(f"{arm.name} has no {', '.join(missing[:4])}{' and more' if len(missing) > 4 else ''} joint: "
                      "the nail beds are found from a MetaHuman body's finger and toe joints")
    aw = np.array(arm.matrix_world, np.float64)
    joints = {b.name: aw[:3, :3] @ np.array(b.head_local, np.float64) + aw[:3, 3] for b in bones}
    parents = {b.name: (b.parent.name if b.parent else b.name) for b in bones}
    wanted = set()
    for d in NM.digits(fingers, toes):
        root = bones[d.last]
        wanted.update([root.name] + [c.name for c in root.children_recursive])
    weights = _weights(body, sorted(wanted))
    if not any(w.any() for w in weights.values()):
        raise Refused(f"{body.name} has no weights on the finger and toe joints: the nail beds are found from them")
    mw = np.array(body.matrix_world, np.float64)
    co = MIO.basis_positions(body.data, np.float64) @ mw[:3, :3].T + mw[:3, 3]
    body.data.calc_loop_triangles()
    tris = MIO.triangles(body.data)
    mm = 1.0 / PB.mm_per_unit(context)
    up = aw[:3, :3] @ np.array([0.0, 0.0, 1.0])             # the rig's up: a toe's back
    out, lost = {}, []
    for kind, on in (("FINGERS", fingers), ("TOES", toes)):
        if not on:
            continue
        nails, miss = NM.make_all(NM.digits(kind == "FINGERS", kind == "TOES"), joints, co, tris, weights, parents,
                                  settings, mm, up)
        out[kind] = nails
        lost += miss
    if not any(out.values()):
        raise Refused(f"No nail bed was found on {body.name}: its tips have no vertices weighted to the last finger "
                      "and toe joints")
    return out, lost


def _material():
    mat = bpy.data.materials.get(MATERIAL)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(MATERIAL)
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.80, 0.62, 0.58, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.3
    mat.diffuse_color = (0.80, 0.62, 0.58, 1.0)
    return mat


def _mesh(name: str, nails, to_local: np.ndarray):
    """A new mesh of the nails (world space points), in the local space `to_local` (4 x 4) maps to."""
    points = np.concatenate([n.points for n in nails])
    offsets = np.cumsum([0] + [len(n.points) for n in nails])
    faces = np.concatenate([n.faces + o for n, o in zip(nails, offsets)])
    uvs = np.concatenate([n.uvs for n in nails]).reshape(-1, 2)
    local = points @ to_local[:3, :3].T + to_local[:3, 3]
    me = bpy.data.meshes.new(name)
    me.from_pydata(local.tolist(), [], faces.tolist())
    layer = me.uv_layers.new(name=UV_NAME)
    MIO.write(layer.data, "uv", uvs)                        # from_pydata keeps the faces' corners in order
    me.validate()
    me.shade_smooth()
    if hasattr(me, "set_sharpness_by_angle"):
        me.set_sharpness_by_angle(angle=np.radians(SHARP_DEGREES))
    me.update()
    return me


def build(context, arm, made: dict, settings: NM.Settings) -> list:
    """Put the nails on the rig: each kind's object made, or its mesh replaced (its materials kept). Returns the
    objects."""
    arm_inverse = arm.matrix_world.inverted()
    bones = set(arm.data.bones.keys())
    out = []
    for kind, nails in made.items():
        if not nails:
            continue
        obj = nails_of(arm, kind)
        if obj is None:
            name = f"{arm.name} {NAMES[kind]}"
            me = _mesh(name, nails, np.array(arm_inverse, np.float64))
            me.materials.append(_material())
            obj = bpy.data.objects.new(name, me)
            next(iter(arm.users_collection), context.scene.collection).objects.link(obj)
            obj.matrix_world = arm.matrix_world
        else:
            garment_atlas.unpack_slots(obj)
            old = obj.data
            me = _mesh(old.name, nails, np.array(obj.matrix_world.inverted(), np.float64))
            for mat in old.materials:
                me.materials.append(mat)
            obj.data = me
            if old.users == 0:
                bpy.data.meshes.remove(old)
            for vg in list(obj.vertex_groups):
                if vg.name in bones:
                    obj.vertex_groups.remove(vg)
        start = 0
        for n in nails:                                     # each nail all on its digit's last joint
            vg = obj.vertex_groups.get(n.digit.last) or obj.vertex_groups.new(name=n.digit.last)
            vg.add(range(start, start + len(n.points)), 1.0, "REPLACE")
            start += len(n.points)
        bind._attach(obj, arm, arm_inverse)                 # parented where it stands, deformed by the rig
        obj[PROP] = {"digits": kind, "shape": settings.shape, "length_mm": settings.length_mm,
                     "thickness_mm": settings.thickness_mm, "curve": settings.curve, "gap_mm": settings.gap_mm,
                     "nails": [n.digit.key for n in nails]}
        out.append(obj)
    return out


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


class MFB_OT_make_nails(bpy.types.Operator):
    """Make nail meshes on the character's fingers and toes: shaped, as long as you set, each weighted fully to its
    last finger or toe joint"""
    bl_idname = "mfb.make_nails"
    bl_label = "Make Nails"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body)",
                             options={"SKIP_SAVE"})
    digits: EnumProperty(name="Nails", default="FINGERS",
                         items=(("FINGERS", "Fingers", "The ten fingernails"),
                                ("TOES", "Toes", "The ten toenails"),
                                ("BOTH", "Both", "The fingernails and the toenails")),
                         description="Which nails to make. Making them again replaces those nails only")
    shape: EnumProperty(name="Shape", items=NM.SHAPES, default="NATURAL", description="The shape of the free edge")
    length_mm: FloatProperty(name="Length (mm)", default=2.0, min=0.0, max=80.0, soft_max=40.0,
                             description="How far the nail reaches past the tip of the finger or toe")
    thickness_mm: FloatProperty(name="Thickness (mm)", default=0.6, min=0.1, max=5.0, soft_max=2.0,
                                description="How thick the nail is (thinner at the cuticle)")
    curve: FloatProperty(name="Curve", subtype="FACTOR", default=0.3, min=0.0, max=1.0,
                         description="How much the free edge arches down and curves across: 0 goes straight on from "
                                     "the nail bed, 1 the most")
    gap_mm: FloatProperty(name="Gap (mm)", default=0.1, min=0.0, max=2.0,
                          description="How far above the skin the nail's underside sits")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def settings(self) -> NM.Settings:
        return NM.Settings(shape=self.shape, length_mm=self.length_mm, thickness_mm=self.thickness_mm,
                           curve=self.curve, gap_mm=self.gap_mm)

    def invoke(self, context, event):
        if not self.armature:
            arm = pick_rig(context)
            self.armature = arm.name if arm else ""
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "digits", expand=True)
        layout.prop(self, "shape")
        col = layout.column(align=True)
        col.prop(self, "length_mm")
        col.prop(self, "thickness_mm")
        layout.prop(self, "curve", slider=True)
        layout.prop(self, "gap_mm")

    def execute(self, context):
        arm = pick_rig(context, self.armature)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a character with an assembled body in this scene"
                        if self.armature else "Select the character: its armature or one of its meshes")
            return {"CANCELLED"}
        s = self.settings()
        try:
            made, lost = make(context, arm, self.digits, s)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        packed = [o.name for o in (nails_of(arm, k) for k, v in made.items() if v)
                  if o is not None and garment_atlas.record(o) is not None]
        objs = build(context, arm, made, s)
        what = " and ".join(_count(len(v), "fingernail" if k == "FINGERS" else "toenail") for k, v in made.items()
                            if v)
        label = dict((k, n) for k, n, _ in NM.SHAPES)[s.shape]
        msg = (f"Made {what} ({label}, {s.length_mm:g} mm past the tips) on {arm.name}: "
               f"{', '.join(o.name for o in objs)}")
        notes = []
        if lost:
            notes.append(f"No nail bed found for {', '.join(lost)}: no nail there")
        if packed:
            notes.append(f"{', '.join(packed)} had a Garment Atlas: the old materials are back, pack them again")
        if notes:
            self.report({"WARNING"}, f"{msg}. {'. '.join(notes)}")
        else:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


class MFB_PT_nail_maker(bpy.types.Panel):
    bl_label = "Nail Maker"
    bl_idname = "MFB_PT_nail_maker"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Makes shaped and long nails that")
        col.label(text="follow the fingers and toes.")
        arm = pick_rig(context)
        if arm is None:
            layout.label(text="Select a character assembled with its body", icon="INFO")
        else:
            layout.label(text=arm.name, icon="ARMATURE_DATA")
            for kind in NAMES:
                obj = nails_of(arm, kind)
                rec = obj.get(PROP) if obj is not None else None
                if rec is not None:
                    label = dict((k, n) for k, n, _ in NM.SHAPES).get(rec.get("shape"), rec.get("shape"))
                    layout.label(text=f"{NAMES[kind]}: {label}, {float(rec.get('length_mm', 0.0)):g} mm",
                                 icon="MESH_DATA")
        row = layout.row()
        row.enabled = arm is not None
        row.operator(MFB_OT_make_nails.bl_idname, icon="MOD_SOLIDIFY")


CLASSES = (MFB_OT_make_nails, MFB_PT_nail_maker)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

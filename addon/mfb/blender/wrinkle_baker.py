"""Wrinkle Map Baker (Expression Editor, Expression Poses tab): sculpt fine wrinkles for an expression and bake them
into the MetaHuman's wrinkle maps, so they show in Unreal when the face makes that expression.

Sculpt Wrinkles poses the face in the selected expression and makes a detailed copy of the head's LOD 0 mesh as it
shows: subdivided (Detail Level), in world space, with the head's UVs, named WRINKLES_<expression>. It records the
wrinkle maps the expression drives (the values RigLogic gives them in that pose, core.wrinkles.driven) and the
posed head's points, so a later bake doesn't depend on the face's pose then.

Bake takes the sculpt's detail with two Cycles bakes onto the posed head (tangent-space normals, from the sculpt and
from the same subdivision unsculpted): the second taken out of the first leaves only what was sculpted
(core.wrinkles.relative). The detail goes into each normal wrinkle texture the expression drives, only where the
masks of its regions cover (a texture is shared by many expressions), over what the texture already has; with
Darken Colour, its creases darken the colour wrinkle textures too. Each result is a new image, saved next to the
.blend (textures/), and takes the place of the texture in the head's material, so the face shows it at once; the
node remembers its first image (`mfb_wrinkle_original`) for Restore Wrinkle Maps. Baking the same sculpt again
starts from the image its last bake started from, while that bake's result is still the texture's image: sculpting
more and baking again doesn't add the earlier detail twice. Unreal reads a normal map's green
the other way: Green Channel says which way the textures are (Unreal's, by default), and the result keeps it.
"""
from __future__ import annotations

import re

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import expression_ui as XU
from . import materials
from . import meshio as MIO
from . import rig
from . import texture_marks as TM
from . import texture_transfer as TT
from .look import own_material
from ..core import texture as T
from ..core import wrinkles as W

PREFIX = "WRINKLES_"
PROP_SCULPT = "mfb_wrinkle_sculpt"      # sculpt object: {"expression", "levels", "maps": [animated map], "values"}
PROP_ARM = "mfb_wrinkle_armature"       # sculpt object: the character's armature
PROP_POSED = "mfb_wrinkle_posed"        # sculpt object: the head's LOD 0 points in the pose, world space, flattened
PROP_BAKED = "mfb_wrinkle_baked"        # sculpt object: {texture: [image it baked over, image it made]}
PROP_ORIGINAL = TM.WRINKLES  # image node: the name of the image it had before the first bake
LAYER = re.compile(r"\w+_(?:wm|cm)\d+_(?:normal|color)")
REACH_MM = 3.0                          # how far the bake looks for the sculpt's surface from the head's


class Refused(Exception):
    """Nothing was changed."""


# --------------------------------------------------------------------------- the head material


def layer_nodes(mat) -> dict[str, bpy.types.Node]:
    """{wrinkle texture: its image node} in a skin material (materials.build_skin labels them by texture)."""
    if mat is None or not mat.use_nodes:
        return {}
    return {n.label: n for n in mat.node_tree.nodes
            if n.type == "TEX_IMAGE" and n.image is not None and LAYER.fullmatch(n.label or "")}


def _mask(mat, region) -> tuple[bpy.types.Image, int] | None:
    """The image and channel (0..3) of a region's mask in the material, or None."""
    nodes = {n.label: n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None}
    packed = materials.wrinkle_masks().get(region)
    for label, channel in ((packed[0], packed[1]) if packed else (None, None), (f"{region}_msk", "r")):
        if label and label in nodes:
            return nodes[label].image, "rgba".index(channel)
    return None


def _pixels(img) -> np.ndarray:
    w, h = img.size
    if not w or not h:
        raise Refused(f"{img.name} has no pixels (its file is missing?)")
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, img.channels)
    if img.channels < 4:
        px = np.concatenate([px[..., :1].repeat(3, axis=2) if img.channels < 3 else px[..., :3],
                             np.ones((h, w, 1), np.float32)], axis=2)
    return px


def _resample(a, h, w) -> np.ndarray:
    """core.texture.resample for one channel too."""
    a = np.asarray(a, np.float32)
    return T.resample(a[..., None], h, w)[..., 0] if a.ndim == 2 else T.resample(a, h, w)


def _srgb(img) -> bool:
    return not img.is_float and img.colorspace_settings.name == "sRGB"


# --------------------------------------------------------------------------- state


def _st(context):
    return context.scene.mfb_wrinkles


def sculpt_of(context):
    """The wrinkle sculpt to bake: the active object, or the one the panel last made."""
    obj = context.active_object
    if obj is not None and PROP_SCULPT in obj:
        return obj
    obj = _st(context).sculpt
    return obj if obj is not None and PROP_SCULPT in obj and obj.name in context.scene.objects else None


class MFB_WrinkleState(bpy.types.PropertyGroup):
    levels: IntProperty(name="Detail Level", default=2, min=1, max=3,
                        description="How many times the sculpt copy is subdivided: each level has four times the "
                                    "faces")
    size: EnumProperty(name="Bake Size", default="2048", items=(
        ("TEXTURE", "As the Texture", "Bake at the wrinkle texture's own size"),
        ("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", "")),
        description="The size of the bake. The detail is scaled to each texture's size")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=2.0, max=4.0,
                            description="How strongly the sculpted detail goes into the normal maps")
    colour: BoolProperty(name="Darken Colour", default=False,
                         description="Also darken the colour wrinkle textures in the creases of the sculpt")
    darken: FloatProperty(name="Darken", default=1.0, min=0.0, max=4.0,
                          description="How dark the creases get in the colour wrinkle textures")
    green: EnumProperty(name="Green Channel", default="DIRECTX", items=(
        ("DIRECTX", "Unreal (Y-)", "The wrinkle textures are as Unreal reads them (DirectX: green down). "
                                   "MetaHuman's are"),
        ("OPENGL", "Blender (Y+)", "The wrinkle textures are as Blender reads them (OpenGL: green up)")))
    sculpt: PointerProperty(type=bpy.types.Object)
    status: StringProperty()


# --------------------------------------------------------------------------- sculpt


def _posed_mesh(name: str, head, world: np.ndarray) -> bpy.types.Mesh:
    """A mesh of the head's faces at `world` points, with its UV maps, smooth."""
    src = head.data
    me = bpy.data.meshes.new(name)
    me.from_pydata(world.tolist(), [], [p.vertices[:] for p in src.polygons])
    for layer in src.uv_layers:
        uv = me.uv_layers.new(name=layer.name)
        MIO.write(uv.data, "uv", MIO.read(layer.data, "uv", 2))
    me.uv_layers.active_index = src.uv_layers.active_index
    MIO.write(me.polygons, "use_smooth", np.ones(len(me.polygons)), bool)
    me.update()
    return me


def _subdivided(context, me, levels: int, name: str) -> bpy.types.Mesh:
    """A copy of a mesh subdivided `levels` times (Catmull-Clark, UVs kept at their borders)."""
    tmp = bpy.data.objects.new("MFB Wrinkle Subdivision (temporary)", me)
    context.scene.collection.objects.link(tmp)
    try:
        mod = tmp.modifiers.new("Subdivision", "SUBSURF")
        mod.levels = mod.render_levels = levels
        graph = context.evaluated_depsgraph_get()
        graph.update()
        out = bpy.data.meshes.new_from_object(tmp.evaluated_get(graph), preserve_all_data_layers=True,
                                              depsgraph=graph)
    finally:
        bpy.data.objects.remove(tmp)
    out.name = name
    return out


def sculpt(context, arm) -> tuple[bpy.types.Object, dict]:
    """Pose the face in the selected expression and make the detailed copy to sculpt (see the module)."""
    head = XU._head_mesh(arm)
    if head is None:
        raise Refused(f"{arm.name} has no head LOD 0 mesh")
    if TM.preview_problem(head.active_material):
        raise Refused(TM.preview_problem(head.active_material))
    layers = layer_nodes(head.active_material)
    if not layers:
        raise Refused(f"{head.name}'s material has no wrinkle textures: assemble the character with Materials on "
                      f"and its textures folder, which holds head_wm1_normal and the masks")
    e = XU._current(context)
    if e is None:
        raise Refused("Select an expression in the list first")
    XU._show_raw(arm, XU._expression_values(arm, XU._graph(arm), e.control))
    context.view_layer.update()
    names = XU._dna(arm).definition.animated_map_names
    values = {n: float(head.get(f"wm_{rig.map_attr_name(n)}", 0.0)) for n in names}
    driven = {t: r for t, r in W.driven(values).items() if t in layers}
    if not driven:
        raise Refused(f"{e.name} drives no wrinkle map this head's material has: pick another expression")
    world = XU._world(head, XU._evaluated_coords(context, head))
    levels = _st(context).levels
    base = _posed_mesh(f"{PREFIX}{e.name} (temporary)", head, world)
    try:
        me = _subdivided(context, base, levels, f"{PREFIX}{e.name}")
    finally:
        bpy.data.meshes.remove(base)
    obj = bpy.data.objects.new(f"{PREFIX}{e.name}", me)
    (head.users_collection[0] if head.users_collection else context.scene.collection).objects.link(obj)
    on = {n: v for n, v in values.items() if v >= W.LEAST}     # map names can be longer than a property key
    obj[PROP_SCULPT] = {"expression": e.name, "levels": levels, "maps": list(on), "values": list(on.values())}
    obj[PROP_ARM] = arm
    obj[PROP_POSED] = world.astype(np.float32).ravel().tolist()
    for o in context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    head.hide_set(True)                 # the copy lies on it: Bake shows it again
    _st(context).sculpt = obj
    return obj, driven


# --------------------------------------------------------------------------- bake


def _bake_normals(state, target, source, size: int, reach: float) -> np.ndarray:
    """Tangent-space normals of `source`'s surface, baked onto `target`'s UVs (h x w x 3, unit). A texel no ray hit
    reads straight up."""
    img = TT._new_image(state, "MFB Wrinkle Bake (temporary)", size, colour=(*W.FLAT, 1.0))
    mat = bpy.data.materials.new("MFB Wrinkle Bake (temporary)")
    state.made.append(mat)
    mat.use_nodes = True
    TT._target_into(mat, img)
    target.data.materials.clear()
    target.data.materials.append(mat)
    layer = state.context.view_layer
    for o in layer.objects:
        o.select_set(False)
    source.select_set(True)
    target.select_set(True)
    layer.objects.active = target
    r = bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", **TT.SWIZZLE,
                            use_selected_to_active=True, use_cage=False,
                            cage_extrusion=reach, max_ray_distance=2.0 * reach, margin=0, use_clear=False,
                            target="IMAGE_TEXTURES", save_mode="INTERNAL")
    if r != {"FINISHED"}:
        raise RuntimeError(f"Cycles bake failed: {r}")
    return W.decode(TT._read(state, img, rgb=True))


def _object(state, name, me):
    obj = bpy.data.objects.new(name, me)
    state.objects.append((obj, me))
    state.context.scene.collection.objects.link(obj)
    return obj


def bake(context, obj) -> list[str]:
    """Bake a wrinkle sculpt into the wrinkle textures it drives (see the module). Returns a line per texture.
    Raises Refused, with nothing changed, when it can't."""
    st = _st(context)
    record, arm = obj.get(PROP_SCULPT), obj.get(PROP_ARM)
    if arm is None or arm.name not in bpy.data.objects:
        raise Refused(f"The character {obj.name} was sculpted for is gone")
    head = XU._head_mesh(arm)
    posed = np.asarray(obj.get(PROP_POSED, []), np.float64).reshape(-1, 3)
    if head is None or len(posed) != len(head.data.vertices):
        raise Refused(f"{arm.name}'s head no longer has the vertices it had when {obj.name} was made: "
                      f"Sculpt Wrinkles again")
    mat = head.active_material
    if TM.preview_problem(mat):
        raise Refused(TM.preview_problem(mat))
    layers = layer_nodes(mat)
    wanted = {t: r for t, r in W.driven(dict(zip(record["maps"], record["values"]))).items()
              if t in layers and (W.is_normal(t) or st.colour)}
    if not wanted:
        raise Refused(f"{record['expression']} drives no wrinkle texture of {mat.name if mat else 'the head'}"
                      f"{'' if st.colour else ' (normal maps; Darken Colour is off)'}")
    masks, notes = {}, []
    for t, regions in wanted.items():
        found = [m for m in (_mask(mat, r) for r in regions) if m is not None]
        if len(found) < len(regions):
            notes.append(f"{t}: {len(regions) - len(found)} of its masks missing")
        if found:
            masks[t] = found
    if not masks:
        raise Refused(f"The masks of {record['expression']}'s wrinkle maps aren't in {mat.name}: they come with the "
                      f"textures (head_wm1_msk_01...)")
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    size = (max(layers[t].image.size[0] for t in masks) if st.size == "TEXTURE" else int(st.size))
    reach = REACH_MM / XU._mm_per_unit(arm, XU._dna(arm)) * max(head.matrix_world.to_scale())
    state = TT._Scene(context)
    try:
        scene = context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        low = _object(state, "MFB Wrinkle Target (temporary)",
                      _posed_mesh("MFB Wrinkle Target (temporary)", head, posed))
        flat = low.data.copy()
        try:
            ref_me = _subdivided(context, flat, int(record["levels"]), "MFB Wrinkle Reference (temporary)")
        finally:
            bpy.data.meshes.remove(flat)
        ref = _object(state, "MFB Wrinkle Reference (temporary)", ref_me)
        graph = context.evaluated_depsgraph_get()
        high_me = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
        high = _object(state, "MFB Wrinkle Sculpt (temporary)", high_me)
        high.matrix_world = obj.matrix_world
        sculpted = _bake_normals(state, low, high, size, reach)
        unsculpted = _bake_normals(state, low, ref, size, reach)
        detail = W.relative(sculpted, unsculpted)
        del sculpted, unsculpted
        darken = W.creases(detail, st.darken) if st.colour else None
        made = []
        baked = obj.get(PROP_BAKED, {})
        for t, found in masks.items():
            node = layers[t]
            img = node.image
            last = baked.get(t)
            if last and img.name == last[1] and last[0] in bpy.data.images:
                img = bpy.data.images[last[0]]      # baking the same sculpt again: over what it baked over last
            w, h = img.size
            weight = W.mask_weight(_resample(_pixels(m)[..., c], h, w) for m, c in found)
            px = _pixels(img)
            if W.is_normal(t):
                d = W._unit(T.resample(detail, h, w))
                rgb, moved = W.bake_normal(px, d, weight, st.strength, st.green == "DIRECTX")
            else:
                base = T.srgb_to_linear(px[..., :3]) if _srgb(img) else px[..., :3]
                rgb, moved = W.bake_colour(base, _resample(darken, h, w), weight)
                if img.colorspace_settings.name == "sRGB":  # a 16-bit one is read as linear; the result is 8-bit
                    rgb = T.linear_to_srgb(rgb)
            out = bpy.data.images.new(f"{t}_wrinkles", w, h, alpha=True)
            out.colorspace_settings.name = img.colorspace_settings.name
            out.pixels.foreach_set(np.concatenate([rgb, px[..., 3:4]], axis=2).ravel())
            where = TT._save(out)
            made.append((node, img, out, f"{t}: {100.0 * float((weight > 0).mean()):.0f}% of it may change, "
                                    f"by up to {moved * 255:.0f}/255, saved {where}"))
    finally:
        state.close()
    record_baked = dict(obj.get(PROP_BAKED, {}))
    for node, base, out, _ in made:
        if PROP_ORIGINAL not in node:
            node[PROP_ORIGINAL] = node.image.name
        base.use_fake_user = True           # no node uses it now: kept for Restore and the next bake of this sculpt
        node.image = out
        record_baked[node.label] = [base.name, out.name]
    obj[PROP_BAKED] = record_baked
    head.hide_set(False)
    return [line for *_, line in made] + notes


def restore(mat) -> int:
    """Give every wrinkle texture node of the material its image from before the first bake. How many. Raises
    Refused, changing nothing, when Neck Seam Match was made over a bake."""
    count = 0
    if any(TM.match_over_bake(node, PROP_ORIGINAL) for node in layer_nodes(mat).values()):
        raise Refused(f"{mat.name}: Neck Seam Match was made over the baked wrinkle maps: restore it there first, "
                      f"then here")
    for node in layer_nodes(mat).values():
        name = node.get(PROP_ORIGINAL)
        if name and name in bpy.data.images:
            node.image = bpy.data.images[name]
            del node[PROP_ORIGINAL]
            count += 1
    return count


# --------------------------------------------------------------------------- operators and panel


class MFB_OT_wrinkle_sculpt(bpy.types.Operator):
    """Pose the face in the selected expression and make a detailed copy of the head to sculpt its wrinkles on"""
    bl_idname = "mfb.wrinkle_sculpt"
    bl_label = "Sculpt Wrinkles"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None and context.mode == "OBJECT"

    def execute(self, context):
        try:
            obj, driven = sculpt(context, XU._arm(context))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _st(context).status = f"Sculpt the wrinkles on {obj.name}, then Bake ({', '.join(sorted(driven))})"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_OT_wrinkle_bake(bpy.types.Operator):
    """Bake the wrinkles sculpted on the selected WRINKLES_ copy into the wrinkle maps its expression drives, where
    their masks cover. The head's material shows the new maps; they are saved next to the .blend file"""
    bl_idname = "mfb.wrinkle_bake"
    bl_label = "Bake"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return sculpt_of(context) is not None

    def execute(self, context):
        try:
            lines = bake(context, sculpt_of(context))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _st(context).status = f"Baked into {len([l for l in lines if 'saved' in l])} wrinkle maps"
        for line in lines:
            print(f"[mfb] {line}")
        self.report({"INFO"}, f"{_st(context).status}: " + "; ".join(lines))
        return {"FINISHED"}


class MFB_OT_wrinkle_restore(bpy.types.Operator):
    """Put back the head's wrinkle maps from before the first bake (the baked files stay on disk)"""
    bl_idname = "mfb.wrinkle_restore"
    bl_label = "Restore Wrinkle Maps"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = XU._arm(context)
        head = arm and XU._head_mesh(arm)
        return bool(head) and any(PROP_ORIGINAL in n for n in layer_nodes(own_material(head)).values())

    def execute(self, context):
        try:
            n = restore(own_material(XU._head_mesh(XU._arm(context))))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _st(context).status = f"Restored {n} wrinkle maps"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_PT_wrinkle_baker(bpy.types.Panel):
    bl_label = "Wrinkle Maps"
    bl_idname = "MFB_PT_wrinkle_baker"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None and context.scene.mfb_expr.mode == "EXPRESSION"

    def draw(self, context):
        st = _st(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(st, "levels")
        row.operator("mfb.wrinkle_sculpt", icon="SCULPTMODE_HLT")
        obj = sculpt_of(context)
        box = col.box()
        if obj is None:
            box.label(text="Sculpt Wrinkles makes a copy to sculpt", icon="INFO")
        else:
            box.label(text=f"{obj.name}: {obj[PROP_SCULPT]['expression']}", icon="OUTLINER_OB_MESH")
        box.prop(st, "strength")
        box.prop(st, "green")
        row = box.row(align=True)
        row.prop(st, "colour")
        sub = row.row()
        sub.enabled = st.colour
        sub.prop(st, "darken")
        box.prop(st, "size")
        box.operator("mfb.wrinkle_bake", icon="RENDER_STILL")
        col.operator("mfb.wrinkle_restore", icon="LOOP_BACK")
        col.label(text="Wrinkle maps show at LOD 0 and 1", icon="INFO")
        if st.status:
            col.label(text=st.status)


CLASSES = (MFB_WrinkleState, MFB_OT_wrinkle_sculpt, MFB_OT_wrinkle_bake, MFB_OT_wrinkle_restore,
           MFB_PT_wrinkle_baker)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_wrinkles = PointerProperty(type=MFB_WrinkleState)


def unregister():
    del bpy.types.Scene.mfb_wrinkles
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

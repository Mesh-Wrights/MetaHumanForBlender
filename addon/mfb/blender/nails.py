"""Nails and Palms (Character Assembler): paint nail polish, and tint the palms and soles, on the body's base colour.

The masks are made from the character's own LOD 0 body each time (core.nails): its rest shape, its skin weights on
the finger and toe joints, its UVs, and the joints of its rig at rest. Apply reads the body's base colour texture
(the original: Apply never paints over its own earlier result), paints a copy, and saves it next to the .blend
(textures/<material>_nails_basecolor.png) or packs it into an unsaved one. The body material shows it through the
image node Transfer Texture's machinery adds and records (texture_transfer._plug), so the base colour texture itself
is never changed, and Restore gives it back. When Hand Detail or Neck Seam Match changes the texture under the nails,
the nails are painted again over the new one with the settings of the last Apply, which the material records (repaint).

Gloss: the polish cover is saved too (textures/<material>_nails_mask.png, Non-Color), and drives a Mix node between
the material's own Roughness and the polish's (1 - Gloss) into the Principled BSDF's Roughness. That is Blender's
material only: Export to Unreal writes the painted base colour and the mask beside the FBX, and nothing in Unreal
reads the gloss without a material change there.

The body material records what Apply made (`mfb_nails`): the token its gloss nodes carry, the images, and the node
whose output fed Roughness before (marked `mfb_nails_from`), which Restore links back.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty

from ..core import nails as NL
from ..core import texture as T
from . import meshio as MIO
from . import penetration as PB
from . import texture_marks as TM
from . import texture_transfer as TT
from .look import own_material

PROP = TM.NAILS               # on the body material: what Apply made; on its gloss nodes: "<token>:<role>"
FROM = PROP + "_from"         # on the node whose output fed Roughness before Apply
IMAGE_NODE = "MFB Nails Base Color"
SUFFIX_COLOUR = "_body_basecolor.png"
SUFFIX_MASK = "_body_nail_mask.png"
MAX_MASK = 4096               # the gloss mask's largest size: the nails are a few dozen texels wide at 2K already

Refused = TT.Refused

STYLE_ITEMS = (
    ("PLAIN", "Plain", "One colour over the nail"),
    ("FRENCH", "French", "A sheer base colour and a tip in the second colour, with the smile line"),
    ("TWO_COLOUR", "Two Colour", "The first colour from the cuticle, the second at the tip"),
    ("CHIPPED", "Chipped", "One colour, worn off in patches at the free edge and the corners"),
    ("NATURAL", "Natural", "No polish: a pinker nail bed and a paler free edge"),
)


class MFB_NailsState(bpy.types.PropertyGroup):
    fingernails: BoolProperty(name="Fingernails", default=True, description="Paint the ten fingernails")
    toenails: BoolProperty(name="Toenails", default=False, description="Paint the ten toenails")
    style: EnumProperty(name="Style", items=STYLE_ITEMS, default="PLAIN")
    colour: FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                default=(0.45, 0.02, 0.04), description="The polish")
    colour2: FloatVectorProperty(name="Second Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                 default=(0.9, 0.88, 0.85),
                                 description="The French tip, the Two Colour tip, and the accent nails")
    coverage: FloatProperty(name="Coverage", subtype="FACTOR", min=0.0, max=1.0, default=1.0,
                            description="How far the polish reaches from the tip towards the cuticle: 1 is the whole "
                                        "nail, less leaves bare nail at the cuticle (grown out)")
    tip: FloatProperty(name="Tip", subtype="FACTOR", min=0.05, max=0.95, default=0.3,
                       description="French and Two Colour: how deep the tip's colour reaches, as a share of the nail")
    gloss: FloatProperty(name="Gloss", subtype="FACTOR", min=0.0, max=1.0, default=0.85,
                         description="How shiny the polish is in Blender (its roughness is 1 - Gloss). Not exported: "
                                     "Unreal gets the colour only")
    accent: BoolProperty(name="Accent Nails", default=False,
                         description="The ring fingernails in the second colour, plain")
    palms: BoolProperty(name="Palms", default=False, description="Tint the palms and the palm side of the fingers")
    soles: BoolProperty(name="Soles", default=False, description="Tint the soles and the underside of the toes")
    tint: FloatVectorProperty(name="Tint", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.8, 0.5, 0.45),
                              description="The colour the palms and soles move towards: lighter, pinker skin")
    strength: FloatProperty(name="Strength", subtype="FACTOR", min=0.0, max=1.0, default=0.3,
                            description="How far the palms and soles move towards the tint. The skin's detail stays")
    status: StringProperty()


SETTINGS = ("fingernails", "toenails", "style", "colour", "colour2", "coverage", "tip", "gloss", "accent", "palms",
            "soles", "tint", "strength")


def _st(context) -> MFB_NailsState:
    return context.scene.mfb_nails


def _has_body(obj) -> bool:
    from .export_ue import is_character_rig
    return is_character_rig(obj) and PB._lod0([obj], "body")[0] is not None


def _rig(context):
    """The character to paint: the active object if it is one with a body (or a mesh of one), else the scene's only
    one."""
    active = context.active_object
    for obj in (active, active.parent if active is not None else None):
        if obj is not None and _has_body(obj):
            return obj
    rigs = [o for o in context.scene.objects if o.type == "ARMATURE" and _has_body(o)]
    return rigs[0] if len(rigs) == 1 else None


def settings(st) -> NL.Settings:
    """The core settings from the panel's: every nail the same, but the accent nails."""
    paint = NL.Paint(style=st.style, colour=tuple(st.colour), colour2=tuple(st.colour2), coverage=st.coverage,
                     tip=st.tip)
    accent = NL.Paint(style="PLAIN", colour=tuple(st.colour2), coverage=st.coverage)
    nails = {}
    for d in NL.digits():
        nails[d.key] = accent if st.accent and d.key.startswith("ring_") else paint
    return NL.Settings(fingernails=st.fingernails, toenails=st.toenails, nails=nails, palms=st.palms,
                       soles=st.soles, tint=tuple(st.tint), strength=st.strength)


# --------------------------------------------------------------------------- the body as the masks read it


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


def body_data(arm, body) -> NL.Body:
    """The LOD 0 body at rest (its Basis) and the rig's joints at rest, in world space, with the UVs its base colour
    texture reads (the render UV map). Raises Refused when the rig or the body lacks the joints the masks need."""
    bones = arm.data.bones
    missing = NL.needed([b.name for b in bones])
    if missing:
        raise Refused(f"{arm.name} has no {', '.join(missing[:4])}{' and more' if len(missing) > 4 else ''} joint: "
                      f"the nails are found from a MetaHuman body's finger and toe joints")
    me = body.data
    uv = next((u for u in me.uv_layers if u.active_render), None) or (me.uv_layers[0] if me.uv_layers else None)
    if uv is None:
        raise Refused(f"{body.name} has no UV map")
    mw = np.array(body.matrix_world)
    co = MIO.basis_positions(me, np.float64) @ mw[:3, :3].T + mw[:3, 3]
    me.calc_loop_triangles()
    tris = MIO.triangles(me)
    loops = MIO.read(me.loop_triangles, "loops", 3, np.int64)
    uvs = MIO.read(uv.data, "uv", 2, np.float64)[loops]
    aw = np.array(arm.matrix_world)
    joints = {b.name: aw[:3, :3] @ np.array(b.head_local) + aw[:3, 3] for b in bones}
    names = [b.name for b in bones]
    wanted = set()
    for side in NL.SIDES:
        wanted.update(NL.hand_joints(names, side))
        wanted.update(NL.foot_joints(names, side))
    weights = _weights(body, sorted(wanted))
    if not any(w.any() for w in weights.values()):
        raise Refused(f"{body.name} has no weights on the hand and foot joints: the nails are found from them")
    return NL.Body(co, NL.vertex_normals(co, tris), tris, uvs, weights, joints, (0.0, 0.0, 1.0))


# --------------------------------------------------------------------------- the gloss nodes


def _gloss_nodes(mat, token) -> dict:
    out = {}
    if token:
        for n in mat.node_tree.nodes:
            v = n.get(PROP)
            if isinstance(v, str) and v.startswith(token + ":"):
                out[v.split(":", 1)[1]] = n
    return out


def _gloss(mat, token, mask, roughness: float) -> None:
    """Drive the Principled BSDF's Roughness: its own value (or link) where the mask is 0, `roughness` where it is
    1. Nodes made on the first Apply are reused after."""
    nt = mat.node_tree
    bsdf = TT._surface(mat)
    have = _gloss_nodes(mat, token)
    if set(have) == {"mask", "mix"}:
        have["mask"].image = mask
        have["mix"].inputs["B"].default_value = roughness
        return
    for n in have.values():
        nt.nodes.remove(n)
    rough = bsdf.inputs["Roughness"]
    src = TT._from(rough)
    loc = bsdf.location
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = tex.label = "MFB Nail Mask"
    tex.image = mask
    tex.location = (loc.x - 700, loc.y - 700)
    tex[PROP] = f"{token}:mask"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.name = mix.label = "MFB Nail Gloss"
    mix.location = (loc.x - 300, loc.y - 600)
    mix[PROP] = f"{token}:mix"
    if src is not None:
        nt.links.new(src, mix.inputs["A"])
        src.node[FROM] = token
        mat[PROP]["from_socket"] = src.identifier
    else:
        mix.inputs["A"].default_value = rough.default_value
    mix.inputs["B"].default_value = roughness
    nt.links.new(tex.outputs["Color"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], rough)


def restore(mat) -> bool:
    """Show the body's own base colour and roughness again: Transfer Texture's restore for the image node, then the
    gloss nodes removed and what fed Roughness linked back. False when Apply recorded nothing. Raises Refused,
    changing nothing, as texture_transfer.restore does."""
    rec = mat.get(PROP) if mat is not None else None
    if rec is None or mat.node_tree is None:
        return False
    TT.restore(mat)                         # refuses before it changes anything
    nt, token = mat.node_tree, rec.get("token")
    for n in _gloss_nodes(mat, token).values():
        nt.nodes.remove(n)
    bsdf = TT._surface(mat)
    for n in nt.nodes:
        if token and n.get(FROM) == token:
            sock = next((s for s in n.outputs if s.identifier == rec.get("from_socket")), None)
            if sock is not None and bsdf is not None and "Roughness" in bsdf.inputs \
                    and not bsdf.inputs["Roughness"].is_linked:
                nt.links.new(sock, bsdf.inputs["Roughness"])
            del n[FROM]
    del mat[PROP]
    return True


# --------------------------------------------------------------------------- apply


def _new_image(name, rgb_or_grey, colour: bool):
    h, w = rgb_or_grey.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    if colour:
        px[..., :3] = T.linear_to_srgb(rgb_or_grey)
    else:
        px[..., :3] = np.clip(rgb_or_grey, 0.0, 1.0)[..., None]
    img.pixels.foreach_set(px.ravel())
    img.update()
    return img


def _paint(mat, data, image, st, made: list) -> tuple:
    """(the painted base colour, its polish mask, where it was saved, core.nails' stats) of nails and palms painted
    over the image `image`. Both images are new, saved and added to `made`; the material isn't changed."""
    w, h = image.size
    if not w or w != h:
        raise Refused(f"{image.name} is {w} x {h}: the body's base colour texture must be square, and found")
    rgb, cover, stats = NL.paint(TT._image_rgb(image, h, w), data, settings(st))
    if not stats["nails"] and not stats["palms"] and not stats["soles"]:
        raise Refused(f"No nail, palm or sole found on the body of {mat.name}: nothing was painted")
    size = min(h, MAX_MASK)
    if size != h:
        cover = T.resample(cover[..., None], size, size)[..., 0]
    out = _new_image(f"{mat.name}_nails_basecolor", rgb, True)
    made.append(out)
    del rgb
    mask = _new_image(f"{mat.name}_nails_mask", cover, False)
    made.append(mask)
    try:
        where = TT._save(out)
        TT._save(mask)
    except (OSError, RuntimeError) as exc:
        raise Refused(f"Couldn't save the painted texture: {exc}") from exc
    return out, mask, where, stats


def _show(mat, out, mask, st) -> None:
    """Show painted nails in the material, and record what they were painted with."""
    TT._plug(mat, out)
    node = TT._parts(mat)["owned"]["image"]
    node.name = node.label = IMAGE_NODE
    old = dict(mat[PROP]) if mat.get(PROP) is not None else {}
    token = old.get("token") or uuid.uuid4().hex[:12]
    values = {k: v if isinstance(v := getattr(st, k), (bool, str, float)) else list(v) for k in SETTINGS}
    mat[PROP] = {**{k: v for k, v in old.items() if k == "from_socket"}, "token": token, "image": out.name,
                 "mask": mask.name, "style": st.style, "settings": json.dumps(values)}
    _gloss(mat, token, mask, 1.0 - st.gloss)


def _painted_body(mat):
    """(the armature, the LOD 0 body) of the character whose body has this material."""
    for arm in bpy.data.objects:
        if arm.type == "ARMATURE":
            body, _ = PB._lod0([arm], "body")
            if body is not None and own_material(body) == mat:
                return arm, body
    raise Refused(f"{mat.name}: the body its nails and palms were painted for is gone: Restore them under Nails and "
                  f"Palms first")


def check_repaint(mat) -> None:
    """Raises Refused when the nails of a material can't be painted again over another texture (repaint)."""
    over = TM.done_over_nails(TT._parts(mat)["owned"]["image"])
    if over:
        raise Refused(f"{mat.name}: an older version of the add-on put the result of {over} over the painted nails and "
                      f"palms. Restore it there first, then do this again")
    if "settings" not in mat[PROP]:
        raise Refused(f"{mat.name}: its nails and palms were painted by an older version of the add-on. Click Apply "
                      f"under Nails and Palms once more first, or Restore")
    _painted_body(mat)


def repaint(mat, image, made: list):
    """Paint a material's nails and palms again as they were, over another image than now (Hand Detail's, Neck Seam
    Match's, or the original). Returns the function that shows them; until then nothing is changed. New images are
    added to `made`. Raises Refused when it can't."""
    check_repaint(mat)
    st = SimpleNamespace(**json.loads(mat[PROP]["settings"]))
    out, mask, _, _ = _paint(mat, body_data(*_painted_body(mat)), image, st, made)
    return lambda: _show(mat, out, mask, st)


def apply(context, arm, st) -> dict:
    """Paint the body's base colour as the panel says. Returns what to report; raises Refused with nothing changed."""
    if arm is None:
        raise Refused("Select a character assembled with its body")
    if not (st.fingernails or st.toenails or st.palms or st.soles):
        raise Refused("Turn on Fingernails, Toenails, Palms or Soles first")
    if context.mode != "OBJECT":
        raise Refused("Switch to Object Mode first")
    body, why = PB._lod0([arm], "body")
    if body is None:
        raise Refused(why or f"{arm.name} has no LOD 0 body mesh")
    mat = body.active_material
    if mat is None or mat.node_tree is None:
        raise Refused(f"{body.name} has no material: assemble it with Materials and Textures on")
    if TM.preview_problem(mat):
        raise Refused(TM.preview_problem(mat))
    state = TT._state(mat)
    if state == "broken":
        raise Refused(TT._broken(mat).replace("Transfer Texture", "Nails and Palms").replace(
            "Restore Base Colour", "Restore"))
    if state == "valid" and mat.get(PROP) is None:
        raise Refused(f"{mat.name} shows a texture Transfer Texture made: restore its base colour first")
    over = TM.done_over_nails(TT._parts(mat)["owned"]["image"]) if state == "valid" else ""
    if over:
        raise Refused(f"{over} was made over the painted nails and palms, and applying them again would wipe it: "
                      f"restore it there, Apply here, then do it again")
    bsdf, base = TT._shown_base(mat)
    if base is None:
        raise Refused(f"{mat.name} has no base colour texture to paint on: assemble the body with Textures on")
    if "Roughness" not in bsdf.inputs:
        raise Refused(f"{mat.name}'s Principled BSDF has no Roughness input")
    data = body_data(arm, body)
    wm = context.window_manager
    wm.progress_begin(0, 2)
    made: list = []
    try:
        wm.progress_update(1)
        out, mask, where, stats = _paint(mat, data, base.image, st, made)
        _show(mat, out, mask, st)
    except Refused:
        for img in made:
            bpy.data.images.remove(img)
        raise
    finally:
        wm.progress_end()
    return {"image": out.name, "where": where, "body": body.name, **stats}


# --------------------------------------------------------------------------- Export to Unreal


def _pixels(img) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, img.channels)


def export_textures(arm, meshes, out, name: str) -> tuple[list[str], str]:
    """Write the painted body base colour (`<name>_body_basecolor.png`) and the nail mask beside an export, when the
    exported LOD 0 body shows Apply's result. Returns (the files written, a warning or "")."""
    body, _ = PB._lod0([arm], "body")
    if body is None or body not in meshes:
        return [], ""
    mat = own_material(body)                    # its own under Unreal Look
    if mat is None or mat.get(PROP) is None:
        return [], ""
    if TT._state(mat) != "valid":
        return [], f"No painted body base colour written: the nodes Nails and Palms added to {mat.name} were " \
                   f"changed. Click Restore, then Apply again"
    image = TT._parts(mat)["owned"]["image"].image
    if image is None or not image.size[0]:
        return [], f"No painted body base colour written: {mat.name}'s painted image has no pixels"
    px = _pixels(image)
    rgb = px[..., :3] if px.shape[2] >= 3 else np.repeat(px[..., :1], 3, axis=2)
    if image.is_float or image.colorspace_settings.name != "sRGB":
        rgb = T.linear_to_srgb(rgb)
    files = []
    p = out / f"{name}{SUFFIX_COLOUR}"
    p.write_bytes(NL.png(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)[::-1]))
    files.append(p.name)
    mask = bpy.data.images.get(str(mat[PROP].get("mask", "")))
    if mask is not None and mask.size[0]:
        grey = _pixels(mask)[..., 0]
        p = out / f"{name}{SUFFIX_MASK}"
        p.write_bytes(NL.png(np.round(np.clip(grey, 0, 1) * 255).astype(np.uint8)[::-1]))
        files.append(p.name)
    return files, ""


# --------------------------------------------------------------------------- operators and panel


class MFB_OT_nails_apply(bpy.types.Operator):
    """Paint the nails, and tint the palms and soles, on a copy of the body's base colour texture, which the body
    material then shows. The original texture is kept: Restore puts it back"""
    bl_idname = "mfb.nails_apply"
    bl_label = "Apply"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _rig(context) is not None

    def execute(self, context):
        st = _st(context)
        try:
            r = apply(context, _rig(context), st)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        parts = []
        if r["nails"]:
            parts.append(f"{len(r['nails'])} nails")
        if r["palms"]:
            parts.append("the palms")
        if r["soles"]:
            parts.append("the soles")
        st.status = f"Painted {', '.join(parts)} on {r['image']}. Saved: {r['where']}"
        missing = [k for k in r["missing"] if (st.fingernails and k.split("_")[0] in NL.FINGERS)
                   or (st.toenails and k.split("_")[0] in NL.TOES)]
        if missing:
            self.report({"WARNING"}, f"{st.status}. Not found on the body: {', '.join(missing)}")
        else:
            self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_nails_restore(bpy.types.Operator):
    """Show the body's own base colour texture and roughness again: remove the nodes Apply added to the body
    material. The painted texture stays in the file"""
    bl_idname = "mfb.nails_restore"
    bl_label = "Restore"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _rig(context) is not None

    def execute(self, context):
        arm = _rig(context)
        body, why = PB._lod0([arm], "body")
        if body is None:
            self.report({"ERROR"}, why or f"{arm.name} has no LOD 0 body mesh")
            return {"CANCELLED"}
        mat = own_material(body)
        try:
            done = restore(mat)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not done:
            self.report({"ERROR"}, f"No painted nails or palms recorded on {body.name}'s material")
            return {"CANCELLED"}
        _st(context).status = f"{mat.name}: base colour texture restored"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_PT_nails(bpy.types.Panel):
    bl_label = "Nails and Palms"
    bl_idname = "MFB_PT_nails"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, arm = _st(context), _rig(context)
        layout = self.layout
        if arm is None:
            layout.label(text="Select a character assembled with its body", icon="INFO")
            return
        layout.label(text=arm.name, icon="OUTLINER_OB_ARMATURE")
        row = layout.row(align=True)
        row.prop(st, "fingernails", toggle=True)
        row.prop(st, "toenails", toggle=True)
        col = layout.column()
        col.enabled = st.fingernails or st.toenails
        col.prop(st, "style")
        if st.style != "NATURAL":
            col.prop(st, "colour")
        if st.style in ("FRENCH", "TWO_COLOUR") or st.accent:
            col.prop(st, "colour2")
        if st.style != "NATURAL":
            col.prop(st, "coverage")
        if st.style in ("FRENCH", "TWO_COLOUR"):
            col.prop(st, "tip")
        col.prop(st, "gloss")
        col.prop(st, "accent")
        layout.label(text="Palms and Soles:")
        row = layout.row(align=True)
        row.prop(st, "palms", toggle=True)
        row.prop(st, "soles", toggle=True)
        col = layout.column()
        col.enabled = st.palms or st.soles
        col.prop(st, "tint")
        col.prop(st, "strength")
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator(MFB_OT_nails_apply.bl_idname, icon="BRUSH_DATA")
        row.operator(MFB_OT_nails_restore.bl_idname, icon="LOOP_BACK")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_NailsState, MFB_OT_nails_apply, MFB_OT_nails_restore, MFB_PT_nails)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_nails = PointerProperty(type=MFB_NailsState)


def unregister():
    del bpy.types.Scene.mfb_nails
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Hand Detail (Body Shape): sculpt knuckle creases, veins and palm lines on a detailed copy of the hands, paint colour
on it if you like, and bake both into the body's textures. The face is left alone.

Sculpt Hands makes the copy, HANDS_<character>: the faces of the body's LOD 0 mesh that the hand and finger joints
move (core.hand_detail), at rest (the Basis, in world space, whatever the rig's pose), subdivided by Detail Level,
with the body's UVs. It records those faces, their points and how much each is the hand's (the hand weight), so a
later bake doesn't depend on the body's pose or shape then. The copy gets an empty colour attribute to paint on
(MFB Hand Paint) and a material that shows the body's base colour with the paint over it. The body is hidden while
the copy lies on it.

Bake takes the sculpt's detail with two Cycles bakes onto the unsculpted hands (tangent-space normals, from the sculpt
and from the same subdivision unsculpted): the second taken out of the first leaves only what was sculpted
(core.hand_detail.relative). A third bake, of the hand weight, says which texels the hands cover and how much each may
change: everything else in a texture stays bit for bit, but for a border of PAD texels past the hands' UV islands,
which the change is carried into so filtering doesn't show the islands' edges. The detail goes into:

- the body's normal map (the image feeding the Normal Map node), over what it has (whiteout blend), by Strength;
- its cavity map (Cavity), from the detail's creases and ridges (core.hand_detail.bake_cavity), three-channel or
  single-channel as the map is;
- its base colour, when the copy was painted: the paint laid over it by its alpha. Nails and Palms stays on top: the
  paint goes into the texture under the nails, and they are painted again over it.

Each result is a new image, saved next to the .blend (textures/), and takes the place of the texture in the body's
material; the node remembers its first image (`mfb_hands_original`) for Restore. Baking the same copy again starts
from the image its last bake started from, while that bake's result is still the node's image: sculpting more and
baking again doesn't add the earlier detail twice. Unreal reads a normal map's green the other way: Green Channel says
which way the body's normal map is (Unreal's, by default), and the result keeps it.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from ..core import hand_detail as HD
from ..core import texture as T
from . import body_ui
from . import meshio as MIO
from . import nails as NA
from . import penetration
from . import texture_marks as TM
from . import texture_transfer as TT
from .look import own_material

PREFIX = "HANDS_"
PROP_SCULPT = "mfb_hands_sculpt"        # copy: {"levels", "hands", "faces", "vertices", "body_vertices", "body_faces",
                                        #        "reach": how far the bake looks, from the size of a hand}
PROP_ARM = "mfb_hands_armature"         # copy: the character's armature
PROP_BODY = "mfb_hands_body"            # copy: the LOD 0 body it was made from
PROP_REST = "mfb_hands_rest"            # copy: the recorded vertices' rest points, world space, flattened
PROP_WEIGHT = "mfb_hands_weight"        # copy: the recorded vertices' hand weight
PROP_BAKED = "mfb_hands_baked"          # copy: {role: [image it baked over, image it made]}
PROP_ORIGINAL = TM.HANDS               # image node: the name of the image it had before the first bake
PROP_ROLE = "mfb_hands_role"            # image node: "normal", "cavity" or "colour", once baked into
PAINT = "MFB Hand Paint"                # the copy's colour attribute to paint on
WEIGHT_ATTR = "MFB Hand Weight"         # the temporary target's: (hand weight, 1, 0, 1)
PREVIEW = "MFB Hand Detail Paint"       # the copy's material
MAX_BAKE = 4096                         # As the Texture bakes at most this size: an 8K float bake takes 1 GB a map
PAD = 2                                 # texels the change is carried past the hands' UV islands
ROLES = ("normal", "cavity", "colour")

Refused = TT.Refused


# --------------------------------------------------------------------------- the body material


def texture_nodes(mat) -> dict:
    """{role: image node} of the body material's textures a bake can change, found by how materials.build_skin wires
    them: "normal" feeds the Normal Map node into the Principled BSDF's Normal, "colour" starts the Base Color chain,
    "cavity" is multiplied into it (its image named *cavity*, or marked by an earlier bake). Under painted nails,
    "colour" is the texture they are painted over."""
    out: dict = {}
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return out
    try:
        bsdf = TT._surface(mat)
        if bsdf is None or bsdf.type != "BSDF_PRINCIPLED":
            return out
        src = TT._from(bsdf.inputs["Normal"])
        if src is not None and src.node.type == "NORMAL_MAP":
            tex = TT._from(src.node.inputs["Color"])
            if tex is not None and tex.node.type == "TEX_IMAGE" and tex.node.image is not None:
                out["normal"] = tex.node
        for inp in TT._path(mat)[1:]:               # the A inputs of the Multiply mixes on the way to Base Color
            b = TT._from(inp.node.inputs["B"])
            if b is not None and b.node.type == "TEX_IMAGE" and b.node.image is not None and (
                    b.node.get(PROP_ROLE) == "cavity" or "cavity" in b.node.image.name.lower()):
                out.setdefault("cavity", b.node)
        _, _, _, base = TT._chain(mat)
        if base is not None and mat.get(TM.NAILS) is not None and TT._state(mat) == "valid" and TT._wired(
                mat, TT._parts(mat)):
            base = TT._parts(mat)["base"]
        if base is not None:
            out["colour"] = base
    except Refused:
        pass
    return out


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
    a = np.asarray(a, np.float32)
    return T.resample(a[..., None], h, w)[..., 0] if a.ndim == 2 else T.resample(a, h, w)


def _srgb(img) -> bool:
    return not img.is_float and img.colorspace_settings.name == "sRGB"


# --------------------------------------------------------------------------- state


def _st(context):
    return context.scene.mfb_hands


def sculpt_of(context):
    """The hands copy to bake: the active object, or the one the panel last made."""
    obj = context.active_object
    if obj is not None and PROP_SCULPT in obj:
        return obj
    obj = _st(context).sculpt
    return obj if obj is not None and PROP_SCULPT in obj and obj.name in context.scene.objects else None


class MFB_HandDetailState(bpy.types.PropertyGroup):
    hands: EnumProperty(name="Hands", default="BOTH", items=(
        ("BOTH", "Both", "Copy both hands"),
        ("LEFT", "Left", "Copy the left hand (the character's left)"),
        ("RIGHT", "Right", "Copy the right hand (the character's right)")))
    levels: IntProperty(name="Detail Level", default=2, min=1, max=3,
                        description="How many times the copy is subdivided: each level has four times the faces")
    size: EnumProperty(name="Bake Size", default="TEXTURE", items=(
        ("TEXTURE", "As the Texture", f"Bake at the body texture's own size (at most {MAX_BAKE})"),
        ("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", "")),
        description="The size of the bake. The detail is scaled to each texture's size")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=2.0, max=4.0,
                            description="How strongly the sculpted detail goes into the normal map")
    cavity: BoolProperty(name="Cavity", default=True,
                         description="Also put the sculpt's creases and ridges into the body's cavity map")
    cavity_strength: FloatProperty(name="Cavity Strength", default=1.0, min=0.0, max=4.0,
                                   description="How strongly the creases and ridges go into the cavity map")
    green: EnumProperty(name="Green Channel", default="DIRECTX", items=(
        ("DIRECTX", "Unreal (Y-)", "The body's normal map is as Unreal reads it (DirectX: green down). "
                                   "MetaHuman's is"),
        ("OPENGL", "Blender (Y+)", "The body's normal map is as Blender reads it (OpenGL: green up)")))
    sculpt: PointerProperty(type=bpy.types.Object)
    status: StringProperty()


# --------------------------------------------------------------------------- the copy


def _weights(obj, names) -> dict:
    """{group name: (V,) weights} for those of `names` the object has a vertex group of, in one pass."""
    index = {obj.vertex_groups[n].index: n for n in names if n in obj.vertex_groups}
    out = {n: np.zeros(len(obj.data.vertices)) for n in index.values()}
    if not index:
        return out
    for v in obj.data.vertices:
        for g in v.groups:
            n = index.get(g.group)
            if n is not None:
                out[n][v.index] = g.weight
    return out


def _uv_layers(me):
    return [(layer.name, MIO.read(layer.data, "uv", 2), layer.active_render) for layer in me.uv_layers]


def _hand_mesh(name: str, body, keep, points) -> bpy.types.Mesh:
    """A mesh of the body's faces `keep` (their corners in order), at `points` (the vertices they use, in the order
    core.hand_detail.submesh numbers them), with the body's UV maps, smooth. The UVs are moved into the first tile
    (0 to 1): a MetaHuman body's lie in the second (UDIM 1002), which its textures repeat into, and a bake writes the
    first only."""
    src = body.data
    faces = [p.vertices[:] for p in src.polygons]
    _, local = HD.submesh(faces, keep)
    starts = MIO.read(src.polygons, "loop_start", dtype=np.int64)
    totals = MIO.read(src.polygons, "loop_total", dtype=np.int64)
    loops = np.concatenate([np.arange(starts[i], starts[i] + totals[i]) for i in keep]) if len(keep) else []
    counts = totals[keep] if len(keep) else np.zeros(0, np.int64)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(points, np.float64).tolist(), [], local)
    for layer_name, uv, render in _uv_layers(src):
        layer = me.uv_layers.new(name=layer_name)
        MIO.write(layer.data, "uv", HD.first_tile(uv[loops], counts))
        layer.active_render = render
    me.uv_layers.active_index = src.uv_layers.active_index
    MIO.write(me.polygons, "use_smooth", np.ones(len(me.polygons)), bool)
    me.update()
    return me


def _subdivided(context, me, levels: int, name: str) -> bpy.types.Mesh:
    """A copy of a mesh subdivided `levels` times (Catmull-Clark, UVs kept at their borders)."""
    tmp = bpy.data.objects.new("MFB Hand Subdivision (temporary)", me)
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


def _preview_material(base_image) -> bpy.types.Material:
    """The copy's material: the body's base colour with the paint over it (the paint attribute holds colour times
    alpha, as Blender's paint brushes leave it on a transparent start)."""
    mat = bpy.data.materials.new(PREVIEW)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.45
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type = "GEOMETRY"
    at.attribute_name = PAINT
    at.location = (-700, -200)
    under = nt.nodes.new("ShaderNodeMix")           # base x (1 - alpha)
    under.data_type = "RGBA"
    under.location = (-450, 100)
    under.inputs["B"].default_value = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(at.outputs["Alpha"], under.inputs["Factor"])
    if base_image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_image
        tex.location = (-750, 200)
        nt.links.new(tex.outputs["Color"], under.inputs["A"])
    else:
        under.inputs["A"].default_value = (0.62, 0.43, 0.35, 1.0)
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.location = (-250, 100)
    nt.links.new(under.outputs["Result"], add.inputs[0])
    nt.links.new(at.outputs["Color"], add.inputs[1])
    nt.links.new(add.outputs[0], bsdf.inputs["Base Color"])
    return mat


def _body(arm):
    body, why = penetration._lod0([arm], "body")
    if body is None:
        raise Refused(why or f"{arm.name} has no LOD 0 body mesh: assemble the character with its body at LOD 0")
    return body


def sculpt(context, arm) -> bpy.types.Object:
    """Make the hands copy to sculpt (see the module). Raises Refused, with nothing made, when it can't."""
    st = _st(context)
    body = _body(arm)
    if body.mode != "OBJECT" or context.mode != "OBJECT":
        raise Refused("Go back to Object Mode first")
    if TM.preview_problem(body.active_material):
        raise Refused(TM.preview_problem(body.active_material))
    nodes = texture_nodes(body.active_material)
    if "normal" not in nodes:
        raise Refused(f"{body.name}'s material has no normal map: assemble the character with Materials on and its "
                      f"textures folder, which holds Body_Normal")
    sides = {"BOTH": ("l", "r"), "LEFT": ("l",), "RIGHT": ("r",)}[st.hands]
    joints = HD.hand_joints([b.name for b in arm.data.bones], sides)
    weights = _weights(body, joints)
    if not any(w.any() for w in weights.values()):
        raise Refused(f"{body.name} has no skin weights on the hand joints ({', '.join(joints[:2]) or 'hand_l'}...): "
                      f"the hands are found from them")
    me = body.data
    weight = HD.hand_weight(weights, len(me.vertices))
    faces = [p.vertices[:] for p in me.polygons]
    keep = HD.region_faces(faces, weight)
    used, _ = HD.submesh(faces, keep)
    mw = np.array(body.matrix_world)
    world = MIO.basis_positions(me, np.float64) @ mw[:3, :3].T + mw[:3, 3]
    rest = world[used].astype(np.float32).astype(np.float64)      # as recorded: a bake rebuilds the hands from it
    reach = max(HD.reach(world[HD.hand_weight({j: weights[j] for j in HD.hand_joints(list(weights), (side,))},
                                              len(me.vertices)) > 0.5]) for side in sides) or HD.reach(rest)
    name = f"{PREFIX}{arm.name}"
    base = _hand_mesh(f"{name} (temporary)", body, keep, rest)
    try:
        copy = _subdivided(context, base, st.levels, name)
    finally:
        bpy.data.meshes.remove(base)
    paint = copy.color_attributes.new(PAINT, "FLOAT_COLOR", "POINT")
    MIO.set_colours(paint, np.zeros((len(copy.vertices), 4), np.float32))
    copy.color_attributes.active_color = paint
    colour = nodes.get("colour")
    if colour is not None and TM.under_nails(body.active_material, colour):
        colour = TT._parts(body.active_material)["owned"]["image"]      # with its nails
    copy.materials.append(_preview_material(colour.image if colour is not None else None))
    obj = bpy.data.objects.new(name, copy)
    (body.users_collection[0] if body.users_collection else context.scene.collection).objects.link(obj)
    obj[PROP_SCULPT] = {"levels": st.levels, "hands": st.hands, "faces": keep.tolist(), "vertices": used.tolist(),
                        "body_vertices": len(me.vertices), "body_faces": len(me.polygons), "reach": reach}
    obj[PROP_ARM] = arm
    obj[PROP_BODY] = body
    obj[PROP_REST] = rest.astype(np.float32).ravel().tolist()
    obj[PROP_WEIGHT] = weight[used].astype(np.float32).tolist()
    for o in context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    body.hide_set(True)                 # the copy lies on it: Bake shows it again
    st.sculpt = obj
    return obj


def show_copy(context, obj, copy_shown: bool) -> None:
    """Show the copy (to sculpt more) and hide the body, or the other way round."""
    body = obj.get(PROP_BODY)
    layer = context.view_layer
    if layer.objects.get(obj.name) is not None:
        obj.hide_set(not copy_shown)
    if body is not None and layer.objects.get(body.name) is not None:
        body.hide_set(copy_shown)
    if copy_shown and layer.objects.get(obj.name) is not None:
        for o in layer.objects:
            o.select_set(False)
        obj.select_set(True)
        layer.objects.active = obj


# --------------------------------------------------------------------------- bake


def _emitting_alpha(made, attribute) -> bpy.types.Material:
    """A temporary material emitting a colour attribute's alpha as grey."""
    mat = bpy.data.materials.new("MFB Hand Bake (temporary)")
    made.append(mat)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type = "GEOMETRY"
    at.attribute_name = attribute
    nt.links.new(at.outputs["Alpha"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _bake(state, target, source, size: int, kind: str, reach: float = 0.0, material=None,
          colour=(0.0, 0.0, 0.0, 1.0)) -> np.ndarray:
    """One Cycles bake onto `target`'s UVs (h x w x 3): NORMAL (tangent space) or EMIT, from `source` (selected to
    active, rays from `reach` out to `reach` in) or, with no source, from the target itself through `material`. No
    margin: a texel no ray hit, or outside the target's UV islands, keeps `colour`."""
    img = TT._new_image(state, "MFB Hand Bake (temporary)", size, colour=colour)
    if material is None:
        material = bpy.data.materials.new("MFB Hand Bake (temporary)")
        state.made.append(material)
        material.use_nodes = True
    TT._target_into(material, img)
    target.data.materials.clear()
    target.data.materials.append(material)
    layer = state.context.view_layer
    for o in layer.objects:
        o.select_set(False)
    if source is not None:
        source.select_set(True)
    target.select_set(True)
    layer.objects.active = target
    r = bpy.ops.object.bake(type=kind, normal_space="TANGENT", **TT.SWIZZLE,
                            use_selected_to_active=source is not None,
                            use_cage=False, cage_extrusion=reach, max_ray_distance=2.0 * reach, margin=0,
                            use_clear=False, target="IMAGE_TEXTURES", save_mode="INTERNAL")
    if r != {"FINISHED"}:
        raise RuntimeError(f"Cycles bake failed: {r}")
    return TT._read(state, img, rgb=True)


def _object(state, name, me):
    obj = bpy.data.objects.new(name, me)
    state.objects.append((obj, me))
    state.context.scene.collection.objects.link(obj)
    return obj


def _as_shown(context, obj) -> bpy.types.Mesh:
    """A mesh of the copy as the viewport shows it when visible (with its modifiers: a Multires added to sculpt more),
    even while it is hidden (a hidden object may not be evaluated)."""
    layer = context.view_layer
    if layer.objects.get(obj.name) is None:
        return obj.data.copy()
    hidden = obj.hide_get()
    obj.hide_set(False)
    try:
        graph = context.evaluated_depsgraph_get()
        graph.update()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), preserve_all_data_layers=True,
                                               depsgraph=graph)
    finally:
        obj.hide_set(hidden)


def _painted(obj) -> bool:
    attr = obj.data.color_attributes.get(PAINT)
    return attr is not None and len(attr.data) > 0 and float(MIO.colours(attr)[:, 3].max()) > 0.5 / 255.0


def _record(obj, body) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the body's faces the copy was made of, their vertices' rest points, their hand weight), checked against the
    body as it is now. Raises Refused when its topology changed."""
    rec = obj[PROP_SCULPT]
    me = body.data
    if len(me.vertices) != int(rec["body_vertices"]) or len(me.polygons) != int(rec["body_faces"]):
        raise Refused(f"{body.name} no longer has the vertices and faces it had when {obj.name} was made: "
                      f"Sculpt Hands again")
    keep = np.asarray(rec["faces"], np.int64)
    used, _ = HD.submesh([p.vertices[:] for p in me.polygons], keep)
    if not np.array_equal(used, np.asarray(rec["vertices"], np.int64)):
        raise Refused(f"{body.name}'s faces changed since {obj.name} was made: Sculpt Hands again")
    rest = np.asarray(obj[PROP_REST], np.float64).reshape(-1, 3)
    weight = np.asarray(obj[PROP_WEIGHT], np.float64)
    return keep, rest, weight


def bake(context, obj) -> list[str]:
    """Bake a hands copy into the body's textures (see the module). Returns a line per texture. Raises Refused, with
    nothing changed, when it can't."""
    st = _st(context)
    arm, body = obj.get(PROP_ARM), obj.get(PROP_BODY)
    if arm is None or arm.name not in bpy.data.objects or body is None or body.name not in bpy.data.objects:
        raise Refused(f"The character {obj.name} was made from is gone")
    keep, rest, weight = _record(obj, body)
    mat = body.active_material
    if TM.preview_problem(mat):
        raise Refused(TM.preview_problem(mat))
    nodes = texture_nodes(mat)
    for node in nodes.values():
        TM.settle(node)
    last = obj.get(PROP_BAKED, {}).get("colour")
    # painted, or painted before and its paint still showing: baking again replaces that bake (the paint was wiped)
    painted = _painted(obj) or bool(last and "colour" in nodes and nodes["colour"].image is not None
                                    and nodes["colour"].image.name == last[1])
    wanted, notes = {}, []
    if "normal" in nodes:
        wanted["normal"] = nodes["normal"]
    if st.cavity:
        if "cavity" in nodes:
            wanted["cavity"] = nodes["cavity"]
        else:
            notes.append(f"no cavity map in {mat.name if mat else 'the body material'}: only the normal map changed")
    if painted:
        if "colour" in nodes:
            wanted["colour"] = nodes["colour"]
        else:
            notes.append(f"the paint isn't baked: {mat.name if mat else 'the body material'} has no base colour "
                         f"texture")
    if not wanted:
        raise Refused(f"{mat.name if mat else body.name} has no normal map, cavity map or base colour texture to bake "
                      f"into: assemble the character with Materials on and its textures folder")
    nails = "colour" in wanted and TM.under_nails(mat, wanted["colour"])
    if nails:
        NA.check_repaint(mat)
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    size = (min(max(n.image.size[0] for n in wanted.values()), MAX_BAKE) if st.size == "TEXTURE" else int(st.size))
    reach = float(obj[PROP_SCULPT]["reach"])
    wm = context.window_manager
    steps = 4 + (2 if painted else 0)
    wm.progress_begin(0, steps)
    made, painted_nails, show_nails = [], [], None
    state = TT._Scene(context)
    try:
        scene = context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        low_me = _hand_mesh("MFB Hand Target (temporary)", body, keep, rest)
        attr = low_me.color_attributes.new(WEIGHT_ATTR, "FLOAT_COLOR", "POINT")
        MIO.set_colours(attr, np.column_stack([weight, np.ones_like(weight), np.zeros_like(weight),
                                               np.ones_like(weight)]))
        low = _object(state, "MFB Hand Target (temporary)", low_me)
        flat = low.data.copy()
        try:
            ref_me = _subdivided(context, flat, int(obj[PROP_SCULPT]["levels"]), "MFB Hand Reference (temporary)")
        finally:
            bpy.data.meshes.remove(flat)
        ref = _object(state, "MFB Hand Reference (temporary)", ref_me)
        high = _object(state, "MFB Hand Sculpt (temporary)", _as_shown(context, obj))
        high.matrix_world = obj.matrix_world
        flat_rgba = (*HD.FLAT, 1.0)
        sculpted = HD.decode(_bake(state, low, high, size, "NORMAL", reach, colour=flat_rgba))
        wm.progress_update(1)
        unsculpted = HD.decode(_bake(state, low, ref, size, "NORMAL", reach, colour=flat_rgba))
        wm.progress_update(2)
        detail = HD.relative(sculpted, unsculpted)
        del sculpted, unsculpted
        cover = _bake(state, low, None, size, "EMIT", material=TT._emitting(state.made, attribute=WEIGHT_ATTR))
        wm.progress_update(3)
        covered = cover[..., 1] > 0.5
        texel_weight = np.where(covered, np.clip(cover[..., 0], 0.0, 1.0), 0.0).astype(np.float32)
        del cover
        if not covered.any():
            raise Refused(f"The bake covered no texel of the hands: check {body.name}'s UV map")
        # carried PAD texels past the islands; further out the detail is flat and the weight 0, as baked
        detail = HD._unit(T.pad(detail, covered, PAD))
        padded = T.pad(covered[..., None].astype(np.float32), covered, PAD)[..., 0] > 0.5
        curv = HD.curvature(detail, padded) if "cavity" in wanted else None
        texel_weight = T.pad(texel_weight[..., None], covered, PAD)[..., 0]
        paint_rgb = paint_a = None
        if "colour" in wanted:
            high.data.materials.clear()
            high.data.materials.append(TT._emitting(state.made, attribute=PAINT))
            paint_rgb = T.pad(_bake(state, low, high, size, "EMIT", reach), covered, PAD)
            wm.progress_update(5)
            high.data.materials.clear()
            high.data.materials.append(_emitting_alpha(state.made, PAINT))
            paint_a = T.pad(_bake(state, low, high, size, "EMIT", reach)[..., :1], covered, PAD)[..., 0]
            wm.progress_update(6)
        baked = obj.get(PROP_BAKED, {})
        for role, node in wanted.items():
            img = node.image
            last = baked.get(role)
            if last and img.name == last[1] and last[0] in bpy.data.images:
                img = bpy.data.images[last[0]]      # baking the same copy again: over what it baked over last
            w, h = img.size
            px = _pixels(img)
            tw = _resample(texel_weight, h, w)
            if role == "normal":
                rgb, moved = HD.bake_normal(px, HD._unit(T.resample(detail, h, w)), tw, st.strength,
                                            st.green == "DIRECTX")
                what = "normal map"
            elif role == "cavity":
                kind = HD.cavity_kind(px)
                rgb, moved = HD.bake_cavity(px, _resample(curv, h, w), tw, st.cavity_strength, kind)
                what = "cavity map (" + ("three-channel" if kind == HD.THREE else "single-channel") + ")"
            else:
                base = T.srgb_to_linear(px[..., :3]) if _srgb(img) else px[..., :3]
                rgb, moved = HD.bake_colour(base, _resample(paint_rgb, h, w), _resample(paint_a, h, w), tw)
                if _srgb(img):                      # back to sRGB where it changed; elsewhere the stored values
                    rgb = np.where((rgb != base).any(axis=-1, keepdims=True), T.linear_to_srgb(rgb), px[..., :3])
                    moved = float(np.abs(rgb - px[..., :3]).max(initial=0.0))
                elif img.is_float:                  # 16-bit or more: read as linear
                    rgb = T.linear_to_srgb(rgb)
                what = "base colour"
            space = img.colorspace_settings.name if not img.is_float else "sRGB" if role == "colour" else "Non-Color"
            out, where = TT.new_texture(f"{Path(img.name).stem}_hands", np.concatenate([rgb, px[..., 3:4]], axis=2),
                                        space, img.is_float)
            made.append((role, node, img, out, f"{what}: {100.0 * float((tw > 0).mean()):.1f}% of it may change, by "
                                               f"up to {moved * 255:.0f}/255, saved {where}"))
        if nails:
            show_nails = NA.repaint(mat, next(m[3] for m in made if m[0] == "colour"), painted_nails)
    except BaseException:
        for out in [*(m[3] for m in made), *painted_nails]:
            bpy.data.images.remove(out)
        raise
    finally:
        state.close()
        wm.progress_end()
    record = dict(obj.get(PROP_BAKED, {}))
    for role, node, base, out, _ in made:
        if not TM.bake_mark(node):          # the first bake, or the first since the user put another image there
            node[PROP_ORIGINAL] = node.image.name
            TM.keep(node.image)
        node[PROP_ROLE] = role
        TM.keep(base)                       # no node uses it now: kept for Restore and the next bake of this copy
        node.image = out
        record[role] = [base.name, out.name]
    obj[PROP_BAKED] = record
    if show_nails is not None:
        show_nails()
    show_copy(context, obj, False)
    return [line for *_, line in made] + notes


def restore(mat) -> int:
    """Give every texture node of the body material a bake changed its image from before the first bake; a neck match
    stays, and so do painted nails, painted again over it. How many nodes. Raises Refused, changing nothing, when the
    nails can't be."""
    count = 0
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return 0
    marked = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.get(PROP_ORIGINAL) is not None]
    for node in marked:
        TM.settle(node)
    marked = [n for n in marked if n[PROP_ORIGINAL] in bpy.data.images]
    made, show_nails = [], None
    try:
        for node in marked:
            if TM.under_nails(mat, node):
                show_nails = NA.repaint(mat, bpy.data.images[node[PROP_ORIGINAL]], made)
    except BaseException:
        for img in made:
            bpy.data.images.remove(img)
        raise
    for node in marked:
        node.image = bpy.data.images[node[PROP_ORIGINAL]]
        del node[PROP_ORIGINAL]
        count += 1
    if show_nails is not None:
        show_nails()
    return count


def _baked_nodes(mat) -> bool:
    return bool(mat is not None and mat.use_nodes and mat.node_tree is not None
                and any(PROP_ORIGINAL in n for n in mat.node_tree.nodes))


# --------------------------------------------------------------------------- operators and panel


class MFB_OT_hands_sculpt(bpy.types.Operator):
    """Make a detailed copy of the character's hands, at rest, to sculpt knuckle creases, veins and palm lines on
    and paint colour on"""
    bl_idname = "mfb.hands_sculpt"
    bl_label = "Sculpt Hands"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None and context.mode == "OBJECT"

    def execute(self, context):
        try:
            obj = sculpt(context, body_ui.body_rig(context))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _st(context).status = (f"Sculpt the detail on {obj.name} ({len(obj.data.polygons):,} faces), paint it if you "
                               f"like, then Bake")
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_OT_hands_bake(bpy.types.Operator):
    """Bake what was sculpted on the HANDS_ copy into the body's normal and cavity maps, and its paint into the base
    colour. The body's material shows the new textures; they are saved next to the .blend file"""
    bl_idname = "mfb.hands_bake"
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
        _st(context).status = f"Baked into {len([line for line in lines if 'saved' in line])} body textures"
        for line in lines:
            print(f"[mfb] {line}")
        self.report({"INFO"}, f"{_st(context).status}: " + "; ".join(lines))
        return {"FINISHED"}


class MFB_OT_hands_show(bpy.types.Operator):
    """Show the HANDS_ copy again to sculpt or paint more (the body is hidden while it is shown)"""
    bl_idname = "mfb.hands_show"
    bl_label = "Sculpt More"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return sculpt_of(context) is not None and context.mode == "OBJECT"

    def execute(self, context):
        obj = sculpt_of(context)
        if context.view_layer.objects.get(obj.name) is None:
            self.report({"ERROR"}, f"{obj.name} isn't in this view layer: include its collection first")
            return {"CANCELLED"}
        show_copy(context, obj, True)
        return {"FINISHED"}


class MFB_OT_hands_restore(bpy.types.Operator):
    """Put back the body's textures from before the first hand bake (the baked files stay on disk)"""
    bl_idname = "mfb.hands_restore"
    bl_label = "Restore Body Textures"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = body_ui.body_rig(context)
        body = penetration._lod0([arm], "body")[0] if arm is not None else None
        return body is not None and _baked_nodes(own_material(body))

    def execute(self, context):
        body = penetration._lod0([body_ui.body_rig(context)], "body")[0]
        try:
            n = restore(own_material(body))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _st(context).status = f"Restored {n} body textures"
        self.report({"INFO"}, _st(context).status)
        return {"FINISHED"}


class MFB_PT_hand_detail(bpy.types.Panel):
    bl_label = "Hand Detail"
    bl_idname = "MFB_PT_hand_detail"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return body_ui.body_rig(context) is not None

    def draw(self, context):
        st = _st(context)
        col = self.layout.column()
        col.row().prop(st, "hands", expand=True)
        row = col.row(align=True)
        row.prop(st, "levels")
        row.operator("mfb.hands_sculpt", icon="SCULPTMODE_HLT")
        obj = sculpt_of(context)
        box = col.box()
        if obj is None:
            box.label(text="Sculpt Hands makes a copy to sculpt", icon="INFO")
        else:
            row = box.row()
            row.label(text=obj.name, icon="OUTLINER_OB_MESH")
            row.operator("mfb.hands_show", text="", icon="HIDE_OFF")
        box.prop(st, "strength")
        box.prop(st, "green")
        row = box.row(align=True)
        row.prop(st, "cavity")
        sub = row.row()
        sub.enabled = st.cavity
        sub.prop(st, "cavity_strength", text="Strength")
        box.prop(st, "size")
        box.operator("mfb.hands_bake", icon="RENDER_STILL")
        col.operator("mfb.hands_restore", icon="LOOP_BACK")
        col.label(text="Static detail: it doesn't deepen as the hand closes", icon="INFO")
        if st.status:
            col.label(text=st.status)


CLASSES = (MFB_HandDetailState, MFB_OT_hands_sculpt, MFB_OT_hands_bake, MFB_OT_hands_show, MFB_OT_hands_restore,
           MFB_PT_hand_detail)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hands = PointerProperty(type=MFB_HandDetailState)


def unregister():
    del bpy.types.Scene.mfb_hands
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

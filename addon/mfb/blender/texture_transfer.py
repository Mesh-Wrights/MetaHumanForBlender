"""Transfer Texture (Expression Editor, Neutral Pose tab): bake the base colour of other meshes onto the head's UVs.

The selected meshes (a painted head conformed onto this one, a clothed body for the neck...) are the sources: copies
of them as the viewport shows them. Cycles bakes from them onto a temporary copy of the head's LOD 0 mesh at its
neutral (its Basis, in world space, so the face's current pose doesn't matter), at the chosen resolution, with no
margin. Each texel takes the source surface nearest to it along the head's normal there, outside or inside: the
bakes from the sources run twice, through two cages of our own (_cages), one barely inside the head whose rays go
out, one barely outside whose rays go in, and each texel keeps the nearer of its two hits:

1. positions: each texel's own, and the points its two rays hit: coverage is a hit within the Ray Distance of the
   head, whatever colour was found there; the texels holding a position are the head's UV islands;
2. colour: each source material's base colour, as emission, so no lighting is baked in, from the side whose hit
   was nearer;
3. region: where the transferred colour is wanted: the head's "MFB Texture Region" vertex group (weights), or the
   face region core.fit.face_region gives, feathered across the mesh (core.texture.feather).

core.texture.compose mixes the colour by coverage x region over the head's own base colour (the MetaHuman map, or
the material's flat base colour), and core.texture.pad extends the result past the islands' borders. The result is
a new image, saved next to the .blend (textures/) or packed into it.

The head material is left as it was, but for a few nodes the transfer adds and marks: an image node with the new
texture, and, when the skin material blends wrinkle maps over its base colour, the difference the wrinkle blend makes
(wrinkled colour - base colour) added to the new texture. So the base colour texture (Head_Basecolor) and the
wrinkle blend still read the original; an expression shows its wrinkles on the transferred paint, and the head looks
as before wherever the transfer kept the base colour. The material records what the transfer relinked
(`mfb_texture_transfer`): a later transfer only changes the new node's image, and Restore Base Colour relinks and
removes the nodes.
"""
from __future__ import annotations

import os
import uuid

import bpy
import numpy as np
from mathutils import Matrix

from . import meshio as MIO
from ..core import fit as F
from ..core import texture as T
from . import expression_ui as XU
from . import fit_report as FR

REGION_GROUP = "MFB Texture Region"
PROP = "mfb_texture_transfer"   # on the head material: what the transfer relinked; on its nodes: the record's token
OUT_NODE = "MFB Transferred Base Color"  # the image node holding the transferred texture
REGION_ATTR = "MFB Texture Region"      # on the temporary target mesh only
# the axes of a normal bake: with none given, it takes those of Render Properties > Bake > Swizzle
SWIZZLE = {"normal_r": "POS_X", "normal_g": "POS_Y", "normal_b": "POS_Z"}


class Refused(Exception):
    """Nothing was changed."""


# --------------------------------------------------------------------------- the head material


def _active_output(nt):
    """The Material Output Cycles renders (and bakes): its own, else the one for all engines."""
    return nt.get_output_node("CYCLES")


def _surface(mat):
    """The node the material's Cycles output shows as its surface, or None."""
    if not getattr(mat, "use_nodes", True) or mat.node_tree is None:
        return None
    out = _active_output(mat.node_tree)
    src = _from(out.inputs["Surface"]) if out is not None else None
    return src.node if src is not None else None


def _from(sock):
    """The output socket linked into an input, or None, as Cycles reads it: a muted link counts as none. Raises
    Refused for a link Blender marks invalid (a loop)."""
    if not sock.is_linked:
        return None
    link = sock.links[0]
    if link.is_muted:
        return None
    if not link.is_valid:
        raise Refused(f"{sock.node.name}'s {sock.name} input is fed through a loop of nodes: can't tell its colour")
    return link.from_socket


def _unmuted(mat, inp):
    """_from(inp), refusing a muted link there: the transfer would replace it, and Restore couldn't give it back."""
    src = _from(inp)
    if src is None and inp.is_linked:
        raise Refused(f"{mat.name}: the link into {inp.node.name}'s {inp.name} is muted: unmute or remove it first")
    return src


def _step(seen, node):
    """Note a node on a walk up the graph; Refused when the walk comes back to it (a loop)."""
    if node.as_pointer() in seen:
        raise Refused(f"{node.name} feeds itself through a loop of nodes: can't tell the base colour")
    seen.add(node.as_pointer())


def _chain(mat):
    """(Principled BSDF, end, to, base): `end` is the output socket holding the base colour before the cavity and AO
    multiplies (the wrinkle blend's last Add, or the base texture's Color), `to` the input it feeds on the way to
    Base Color (a Multiply's A, or Base Color), `base` the image node at the start of that chain. `end` and `base` are
    None when Base Color has no input (a head assembled without textures). The chain is followed as
    materials.build_skin makes it: Multiply mixes (input A), then wrinkle Adds (input 0), then an image node reading
    the UVs as they are; the image's name doesn't matter. Raises Refused for anything else: it can't tell what the
    base colour is."""
    bsdf = _surface(mat)
    if bsdf is None or bsdf.type != "BSDF_PRINCIPLED":
        raise Refused(f"{mat.name}'s surface isn't a Principled BSDF: can't tell its base colour")
    to = bsdf.inputs["Base Color"]
    sock = _unmuted(mat, to)
    if sock is None:
        return bsdf, None, to, None
    seen = set()
    while sock is not None and sock.node.type == "MIX" and sock.node.data_type == "RGBA" \
            and sock.node.blend_type == "MULTIPLY":
        _step(seen, sock.node)
        to = sock.node.inputs["A"]
        sock = _unmuted(mat, to)
    src = sock
    node = sock.node if sock is not None else None
    while node is not None and node.type == "VECT_MATH" and node.operation == "ADD":
        _step(seen, node)
        src = _from(node.inputs[0])
        node = src.node if src is not None else None
    if node is None or node.type != "TEX_IMAGE" or node.image is None:
        what = node.name if node is not None else "nothing"
        raise Refused(f"{mat.name}'s Base Color comes from {what}, not a base colour texture: can't tell what "
                      f"to transfer onto")
    if src.identifier != "Color":
        raise Refused(f"{mat.name}'s Base Color comes from the {src.name} output of {node.name}, not its Color: "
                      f"can't tell what to transfer onto")
    if _from(node.inputs["Vector"]) is not None:
        raise Refused(f"{mat.name}: its base colour texture ({node.name}) reads mapped coordinates; Transfer Texture "
                      f"bakes onto the head's UVs as they are")
    return bsdf, sock, to, node


def _path(mat) -> list:
    """The inputs on the way to the active surface's Base Color, as _chain follows them: Base Color, then the A input
    of each Multiply mix feeding it. Empty when the surface isn't a Principled BSDF."""
    bsdf = _surface(mat)
    if bsdf is None or bsdf.type != "BSDF_PRINCIPLED":
        return []
    path, seen = [bsdf.inputs["Base Color"]], set()
    sock = _from(path[-1])
    while sock is not None and sock.node.type == "MIX" and sock.node.data_type == "RGBA" \
            and sock.node.blend_type == "MULTIPLY":
        _step(seen, sock.node)
        path.append(sock.node.inputs["A"])
        sock = _from(path[-1])
    return path


def _on_path(mat, node, identifier) -> bool:
    """Whether input `identifier` of `node` is on the way to the active surface's Base Color."""
    return node is not None and any(i.node == node and i.identifier == identifier for i in _path(mat))


MARK_END, MARK_TO, MARK_BASE = PROP + "_end", PROP + "_to", PROP + "_base"


def _parts(mat):
    """What the transfer recorded on the material: the record, its token, the nodes it added ({role: node}, found
    by their mark, whatever their names now), and the marked nodes it relinked: `end` (whose output fed `to`
    before), `to`, `base` (the base colour texture). None when no transfer is recorded."""
    rec = mat.get(PROP)
    nt = mat.node_tree
    if rec is None or nt is None:
        return None
    token = rec.get("token")
    p = {"rec": rec, "token": token if isinstance(token, str) and token else None, "owned": {},
         "end": None, "to": None, "base": None, "twice": []}
    if p["token"] is None:
        return p                            # not a record of this kind: nothing is matched by it
    for n in nt.nodes:
        v = n.get(PROP)
        if isinstance(v, str) and v.startswith(p["token"] + ":"):
            role = v.split(":", 1)[1]
            if role in p["owned"]:
                p["twice"].append(n.name)   # a copy of one of them (Blender copies custom properties)
            p["owned"][role] = n
        for key, name in ((MARK_END, "end"), (MARK_TO, "to"), (MARK_BASE, "base")):
            if n.get(key) == p["token"]:
                if p[name] is not None:
                    p["twice"].append(n.name)
                p[name] = n
    return p


def _state(mat) -> str:
    """"none"; "stale" (no node of the record is left: the material assembled again, the nodes deleted; or a record
    without a token); "valid"; or "broken" (some of its nodes are gone, or a node carries a mark another has too)."""
    p = _parts(mat)
    if p is None:
        return "none"
    if p["twice"]:
        return "broken"
    if p["token"] is None or not p["owned"]:
        return "stale"
    rec = p["rec"]
    need = {"image", "diff", "add"} if rec.get("wrinkles") else {"image"}
    if set(p["owned"]) != need or p["to"] is None or (rec.get("end_socket") and p["end"] is None) \
            or (rec.get("has_base") and p["base"] is None):
        return "broken"
    return "valid"


def _socket(node, sockets, identifier):
    return next((s for s in sockets if s.identifier == identifier), None) if node is not None and identifier else None


def restore(mat) -> bool:
    """Undo what the transfer did to the material: remove the nodes it added (those carrying its mark; a node of the
    user's, of any name, stays) and link `end` into `to` again. False when no transfer is recorded. Raises Refused,
    changing nothing, when its nodes are still there but the one to link back is gone."""
    p = _parts(mat)
    if p is None:
        return False
    nt, rec = mat.node_tree, p["rec"]
    if p["twice"]:
        raise Refused(f"{mat.name}: {', '.join(p['twice'])} is a copy of a node Transfer Texture added or relinked; "
                      f"delete the copy first")
    end = _socket(p["end"], p["end"].outputs if p["end"] else (), rec.get("end_socket", ""))
    to = _socket(p["to"], p["to"].inputs if p["to"] else (), rec.get("to_socket", ""))
    if p["owned"] and (to is None or (rec.get("end_socket") and end is None)):
        raise Refused(f"{mat.name}: the node {'that fed' if to is not None else 'fed by'} the transferred colour is "
                      f"gone; delete the nodes Transfer Texture added by hand and reconnect the base colour")
    for n in p["owned"].values():
        nt.nodes.remove(n)
    if end is not None and to is not None and not to.is_linked:
        nt.links.new(end, to)
    if p["token"] is not None:
        for n in nt.nodes:
            for key in (MARK_END, MARK_TO, MARK_BASE):
                if n.get(key) == p["token"]:
                    del n[key]
    del mat[PROP]
    return True


def _plug(mat, image):
    """Show `image` as the head's base colour: in the transfer's own image node when the material has one, else in
    nodes added and marked now (see the module's docstring), recorded on the material. Only the link on the way to
    Base Color is replaced: another input the same socket feeds keeps it."""
    nt = mat.node_tree
    state = _state(mat)
    if state == "valid":
        _parts(mat)["owned"]["image"].image = image
        return
    if state == "broken":
        raise Refused(_broken(mat))
    if state == "stale":
        restore(mat)
    bsdf, end, to, base = _chain(mat)
    token = uuid.uuid4().hex[:12]

    def new(kind, role, name, x, y):
        node = nt.nodes.new(kind)
        node.name = node.label = name
        node[PROP] = f"{token}:{role}"
        node.location = (x, y)
        return node

    loc = end.node.location if end is not None else bsdf.location
    tex = new("ShaderNodeTexImage", "image", OUT_NODE, loc.x, loc.y + 400)
    tex.image = image
    if base is not None:
        tex.interpolation = base.interpolation
    out = tex.outputs["Color"]
    wrinkles = end is not None and end.node != base
    if wrinkles:                            # add what the wrinkle blend changes to the new texture
        diff = new("ShaderNodeVectorMath", "diff", "MFB Wrinkle Difference", loc.x + 200, loc.y + 400)
        diff.operation = "SUBTRACT"
        nt.links.new(end, diff.inputs[0])
        nt.links.new(base.outputs["Color"], diff.inputs[1])
        add = new("ShaderNodeVectorMath", "add", "MFB Transferred With Wrinkles", loc.x + 400, loc.y + 400)
        add.operation = "ADD"
        nt.links.new(tex.outputs["Color"], add.inputs[0])
        nt.links.new(diff.outputs[0], add.inputs[1])
        out = add.outputs[0]
    nt.links.new(out, to)
    to.node[MARK_TO] = token
    if end is not None:
        end.node[MARK_END] = token
        base[MARK_BASE] = token
    mat[PROP] = {"token": token, "end_socket": end.identifier if end is not None else "",
                 "to_socket": to.identifier, "wrinkles": wrinkles, "has_base": base is not None}


def _image_rgb(img, h, w) -> np.ndarray:
    iw, ih = img.size
    if not iw or not ih:
        raise Refused(f"{img.name} has no pixels (its file is missing?)")
    px = np.empty(iw * ih * img.channels, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(ih, iw, img.channels)
    rgb = px[..., :3] if img.channels >= 3 else np.repeat(px[..., :1], 3, axis=2)
    del px
    if not img.is_float and img.colorspace_settings.name == "sRGB":
        rgb = T.srgb_to_linear(rgb)
    return T.resample(rgb, h, w)


def _broken(mat) -> str:
    p = _parts(mat)
    if p and p["twice"]:
        return (f"{mat.name}: {', '.join(p['twice'])} is a copy of a node Transfer Texture added or relinked: delete "
                f"the copy, then transfer again")
    return f"The nodes Transfer Texture added to {mat.name} were changed: Restore Base Colour first"


def _wired(mat, p) -> bool:
    """Whether the transfer's nodes are still wired as _plug wired them, onto the active Base Color path: the image's
    Color into `to`; or, with the wrinkle blend, the image's Color and (the blend's end - the base's Color) added into
    `to`."""
    rec, own = p["rec"], p["owned"]
    to = _socket(p["to"], p["to"].inputs if p["to"] else (), rec.get("to_socket", ""))
    if to is None or not _on_path(mat, p["to"], to.identifier):
        return False

    def fed(inp, node, output):
        src = _from(inp)
        return src is not None and src.node == node and src.identifier == output

    image = own["image"]
    if not rec.get("wrinkles"):
        return fed(to, image, "Color")
    add, diff, base = own["add"], own["diff"], p["base"]
    end = _socket(p["end"], p["end"].outputs, rec.get("end_socket", "")) if p["end"] is not None else None
    return (end is not None and base is not None and fed(to, add, add.outputs[0].identifier)
            and fed(add.inputs[0], image, "Color") and fed(add.inputs[1], diff, diff.outputs[0].identifier)
            and fed(diff.inputs[0], end.node, end.identifier) and fed(diff.inputs[1], base, "Color"))


def _shown_base(mat):
    """(Principled BSDF, base colour image node or None): what the head shows as its own base colour, which the
    transfer fills from. With a transfer in place, or one whose nodes were deleted but whose relinked nodes are still
    there (the graph _plug will put back), the marked base; else what _chain finds. Raises Refused when it can't
    tell, or when the base reads mapped coordinates."""
    p = _parts(mat)
    state = _state(mat)
    revive = False
    if state == "stale" and p["token"] is not None and p["to"] is not None:
        to = _socket(p["to"], p["to"].inputs, p["rec"].get("to_socket", ""))
        revive = to is not None and not to.is_linked and _on_path(mat, p["to"], to.identifier)
    if state == "valid" and not _wired(mat, p):
        shows = p["owned"]["add" if p["rec"].get("wrinkles") else "image"]
        raise Refused(f"{mat.name}'s Base Color no longer comes from the nodes Transfer Texture added ({shows.name}) "
                      f"as they were wired: wire them again, or Restore Base Colour")
    if state == "valid" or revive:
        bsdf, base = _surface(mat), p["base"]
        if bsdf is None or bsdf.type != "BSDF_PRINCIPLED":
            raise Refused(f"{mat.name}'s surface isn't a Principled BSDF: can't tell its base colour")
        if p["rec"].get("has_base") and (base is None or base.type != "TEX_IMAGE" or base.image is None):
            raise Refused(f"{mat.name}: the base colour texture the transfer recorded is gone: Restore Base Colour")
    else:
        bsdf, _, _, base = _chain(mat)
    if base is not None and _from(base.inputs["Vector"]) is not None:
        raise Refused(f"{mat.name}: its base colour texture ({base.name}) reads mapped coordinates; Transfer Texture "
                      f"bakes onto the head's UVs as they are")
    return bsdf, base


def _base_pixels(mat, h, w) -> tuple[np.ndarray, str]:
    """The head's own base colour (linear RGB, h x w), and what it is, for the report: the base colour texture
    (the original: a transfer never changes it), or the Principled BSDF's flat Base Color."""
    bsdf, base = _shown_base(mat)
    if base is None:
        c = np.array(bsdf.inputs["Base Color"].default_value[:3], np.float32)
        return np.broadcast_to(c, (h, w, 3)).copy(), "the material's flat base colour"
    return _image_rgb(base.image, h, w), base.image.name


# --------------------------------------------------------------------------- the bakes


def _colour_socket(mat):
    """The socket holding a source material's base colour: the Base Color (or Color) input of the shader its
    output shows. None when it shows no shader (its viewport colour is used). Raises Refused when it shows
    something else (a Mix Shader, a group...): which paint would show can't be told."""
    node = _surface(mat)
    if node is None:
        return None
    sock = next((node.inputs[n] for n in ("Base Color", "Color") if n in node.inputs), None)
    if node.type == "GROUP" or sock is None:
        raise Refused(f"{mat.name}'s surface is {node.name} ({node.bl_label}), not one shader with a base colour: "
                      f"connect the shader with the paint to the Material Output")
    return sock


def _emission_copy(mat, made, flat) -> bpy.types.Material:
    """A copy of a source material that emits its base colour (the flat viewport colour when it shows no shader,
    noted in `flat`)."""
    sock = _colour_socket(mat)
    cp = mat.copy()
    made.append(cp)
    if sock is None:
        flat.append(mat.name)
        cp.use_nodes = True
        nt = cp.node_tree
        nt.nodes.clear()
        out, em = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = tuple(mat.diffuse_color)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return cp
    nt = cp.node_tree
    out = _active_output(nt)
    node = nt.nodes[sock.node.name]
    sock = next(i for i in node.inputs if i.identifier == sock.identifier)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    src = _from(sock)
    if src is not None:
        nt.links.new(src, em.inputs["Color"])
    else:
        v = tuple(sock.default_value)
        em.inputs["Color"].default_value = v if len(v) == 4 else (*v[:3], 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return cp


def _emitting(made, colour=None, attribute=None, box=None) -> bpy.types.Material:
    """A temporary material emitting a flat colour, a colour attribute, or (`box`: (lowest corner, size)) each
    point's world position, as (position - corner) / size, which is above 0 inside the box: black means no hit."""
    mat = bpy.data.materials.new("MFB Transfer (temporary)")
    made.append(mat)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    if box is not None:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sub = nt.nodes.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = tuple(box[0])
        scl = nt.nodes.new("ShaderNodeVectorMath"); scl.operation = "SCALE"
        scl.inputs["Scale"].default_value = 1.0 / box[1]
        nt.links.new(geo.outputs["Position"], sub.inputs[0])
        nt.links.new(sub.outputs[0], scl.inputs[0])
        nt.links.new(scl.outputs[0], em.inputs["Color"])
    elif attribute:
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_type = "GEOMETRY"
        at.attribute_name = attribute
        nt.links.new(at.outputs["Color"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = colour or (1.0, 1.0, 1.0, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _target_into(mat, image):
    """Make an image node, the active one, the bake's destination in a material."""
    nt = mat.node_tree
    node = nt.nodes.get("MFB Bake Target") or nt.nodes.new("ShaderNodeTexImage")
    node.name = "MFB Bake Target"
    node.image = image
    for n in nt.nodes:
        n.select = n == node
    nt.nodes.active = node


def _read(state, img, rgb=False) -> np.ndarray:
    """A bake's pixels (h x w x 3, or h x w from its red channel), then the image is removed, so at most one
    full-size bake image and its read-back are held at a time."""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    out = px[..., :3].copy() if rgb else px[..., 0].copy()
    del px
    state.images.remove(img)
    bpy.data.images.remove(img)
    return out


class _Scene:
    """Holds what the bakes change in the scene and gives it back: render engine, samples, bake settings,
    selection; and removes what they made. The user's objects and materials aren't changed."""

    def __init__(self, context):
        self.context = context
        scene, layer = context.scene, context.view_layer
        self.engine = scene.render.engine
        self.samples = scene.cycles.samples if hasattr(scene, "cycles") else None
        b = scene.render.bake
        self.bake = {k: getattr(b, k) for k in ("use_selected_to_active", "use_cage", "cage_extrusion",
                                                 "max_ray_distance", "margin", "margin_type", "use_clear",
                                                 "target")}
        self.active = layer.objects.active
        self.selected = [o for o in layer.objects if o.select_get()]
        self.made = []                      # temporary materials
        self.images = []
        self.objects = []                   # (object, its mesh)

    def close(self):
        scene, layer = self.context.scene, self.context.view_layer
        for obj, me in self.objects:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)
        for mat in self.made:
            bpy.data.materials.remove(mat)
        for img in self.images:
            bpy.data.images.remove(img)
        scene.render.engine = self.engine
        if self.samples is not None:
            scene.cycles.samples = self.samples
        for k, v in self.bake.items():
            setattr(scene.render.bake, k, v)
        for o in layer.objects:
            o.select_set(o in self.selected)
        layer.objects.active = self.active


def _target(state, head) -> tuple[bpy.types.Object, np.ndarray]:
    """A copy of the head's LOD 0 mesh at its neutral, in world space, without shape keys, modifiers or parent, with
    its UV maps, split into the triangles Blender bakes it as; and the head's vertex normals there (of its own
    faces, not the triangles). The bake reads a cage's point from the cage's triangle of the same number: a quad
    the cage split the other way (a near-degenerate quad, offset) would send that texel's ray sideways. Triangles
    split one way only."""
    world = XU._world(head, XU._basis_coords(head))
    src = head.data
    quad = bpy.data.meshes.new("MFB Transfer Normals (temporary)")
    try:
        quad.from_pydata(world.tolist(), [], [p.vertices[:] for p in src.polygons])
        nor = MIO.vertex_normals(quad, np.float64)
    finally:
        bpy.data.meshes.remove(quad)
    src.calc_loop_triangles()
    loops = MIO.read(src.loop_triangles, "loops", 3, np.int64).ravel()
    me = bpy.data.meshes.new("MFB Transfer Target (temporary)")
    obj = bpy.data.objects.new("MFB Transfer Target (temporary)", me)
    state.objects.append((obj, me))
    state.context.scene.collection.objects.link(obj)
    me.from_pydata(world.tolist(), [], MIO.triangles(src).tolist())
    for layer in src.uv_layers:
        uv = me.uv_layers.new(name=layer.name)
        MIO.write(uv.data, "uv", MIO.read(layer.data, "uv", 2)[loops])
        uv.active_render = layer.active_render
    me.uv_layers.active_index = src.uv_layers.active_index
    me.update()
    return obj, nor


def _source_copies(state, sources) -> tuple[list, list]:
    """Temporary copies of the sources as the view layer shows them (modifiers applied, the materials their faces
    show then: Geometry Nodes', and an object's own where a slot is linked to the object), placed as the sources are
    and carrying their object colour, pass index and custom properties (shaders may read them through Object Info or
    Attribute nodes; Object Info's Random can't be kept; a sheared source is refused); and the material slots each
    copy's faces use. The bakes work on these copies, so the user's objects and slots are untouched."""
    graph = state.context.evaluated_depsgraph_get()
    objs, used_slots = [], []
    for o in sources:
        ev = o.evaluated_get(graph)
        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=graph)
        obj = bpy.data.objects.new("MFB Transfer Source (temporary)", me)
        state.objects.append((obj, me))
        whole = ev.matrix_world.copy()
        kept = Matrix.LocRotScale(*whole.decompose())
        lin, lin_kept = np.array(whole.to_3x3()), np.array(kept.to_3x3())
        if np.abs(lin - lin_kept).max() > 1e-6 * max(np.abs(lin).max(), 1e-12):   # the linear part only
            raise Refused(f"{o.name} is sheared (turned under an unevenly scaled parent): no copy of it can be placed "
                          f"and shaded as it is. Apply its transform (Object > Apply > All Transforms) first")
        obj.matrix_world = kept
        obj.color = o.color
        obj.pass_index = o.pass_index
        for k in o.keys():
            try:
                obj[k] = o[k]
            except (TypeError, ValueError):
                pass
        state.context.scene.collection.objects.link(obj)
        objs.append(obj)
        for i, slot in enumerate(o.material_slots):
            if slot.link == "OBJECT" and i < len(me.materials):
                me.materials[i] = slot.material
        used = sorted(set(_ints(me.polygons, "material_index").tolist())) if len(me.polygons) else []
        if not me.materials or any(i >= len(me.materials) or me.materials[i] is None for i in used):
            raise Refused(f"{o.name} has no material on some of its faces: give it its painted material")
        for i in used:
            _colour_socket(me.materials[i])
        used_slots.append(used)
    return objs, used_slots


def _ints(seq, attr) -> np.ndarray:
    return MIO.read(seq, attr, dtype=np.int32)


def _cages(state, target, nor, reach) -> tuple[bpy.types.Object, bpy.types.Object]:
    """The bakes' two cages: the target with each vertex moved along the head's normal there (`nor`) by a hair, in,
    then out. Blender's bake casts from the cage through the head point and takes the first surface it meets, so the
    rays from the inner cage go out and meet the nearest source surface outside, those from the outer cage go in and
    meet the nearest inside, each along the normal interpolated across the triangle. The nearer of the two is the
    texel's. The hair is 0.1% of `reach`, and wide enough for 32-bit positions where the head lies: a source within
    it of the head is met either way.

    Starting both rays at the head is what keeps a farther surface out (#104): a cage set out per vertex, past the
    nearest source surface there, passes above a second surface between two vertices whose heights differ, or where
    the normals turn fast (the lid folds, the lip slit), and its rays take that one."""
    me = target.data
    co = MIO.positions(me, np.float64)
    hair = max(reach * 1e-3, 4e-6 * float(np.abs(co).max()))
    cages = []
    for side, name in ((-1.0, "Inner"), (1.0, "Outer")):
        cm = me.copy()
        obj = bpy.data.objects.new(f"MFB Transfer {name} Cage (temporary)", cm)
        state.objects.append((obj, cm))
        state.context.scene.collection.objects.link(obj)
        MIO.set_positions(cm, co + nor * (side * hair))
        cm.update()
        cages.append(obj)
    return cages[0], cages[1]


def _bake(state, target, sources, image, material, cage=None, max_dist=0.0):
    """One Cycles emission bake into `image`, from the sources onto the target (or from the target itself). No
    margin: a texel no ray hit stays as it was (black), so coverage is only what the rays hit; the result is padded
    past the islands afterwards (core.texture.pad). The cage is `cage` (see _cages), whatever the scene's bake
    settings name."""
    layer = state.context.view_layer
    _target_into(material, image)
    target.data.materials.clear()
    target.data.materials.append(material)
    for o in layer.objects:
        o.select_set(False)
    for o in [target, *sources]:
        o.select_set(True)
    layer.objects.active = target
    r = bpy.ops.object.bake(type="EMIT", use_selected_to_active=bool(sources), use_cage=cage is not None,
                            cage_object=cage.name if cage is not None else "", cage_extrusion=0.0,
                            max_ray_distance=max_dist, margin=0, use_clear=False,
                            target="IMAGE_TEXTURES", save_mode="INTERNAL")
    if r != {"FINISHED"}:
        raise RuntimeError(f"Cycles bake failed: {r}")


def _new_image(state, name, size, colour=(0.0, 0.0, 0.0, 1.0)):
    img = bpy.data.images.new(name, size, size, alpha=True, float_buffer=True)
    img.generated_color = colour
    state.images.append(img)
    return img


def region_weights(head, mesh) -> tuple[np.ndarray, str]:
    """Per head vertex, how much the transferred colour is wanted (0 to 1, before feathering): the head's
    MFB Texture Region vertex group, else the face region of its DNA mesh's UVs."""
    group = head.vertex_groups.get(REGION_GROUP)
    if group is None:
        return F.face_region(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs,
                             mesh.faces).astype(np.float64), "face region"
    w = np.zeros(len(head.data.vertices))
    gi = group.index
    for v in head.data.vertices:
        for g in v.groups:
            if g.group == gi:
                w[v.index] = g.weight
    return w, f"vertex group {REGION_GROUP}"


def _free_path(name, ext) -> str:
    """A file for an image next to the .blend, in textures/ (made when it isn't there), that doesn't exist yet."""
    folder = bpy.path.abspath("//textures")
    os.makedirs(folder, exist_ok=True)
    stem = bpy.path.clean_name(name)
    path, n = os.path.join(folder, f"{stem}{ext}"), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, f"{stem}_{n}{ext}"), n + 1
    return path


def new_texture(name, values, space: str, deep: bool) -> tuple[bpy.types.Image, str]:
    """(a new image, where it was saved: see _save) of `values` (h, w, 4) as its file stores them, read in the colour
    space `space`. `deep`: 16 bits a channel, for what was made from a texture with more than 8: a normal map in 8
    bits shows bands on smooth skin. (Blender's own Image.save writes 8.)"""
    h, w = values.shape[:2]
    if not deep:
        img = bpy.data.images.new(name, w, h, alpha=True)
        img.colorspace_settings.name = space
        img.pixels.foreach_set(np.asarray(values, np.float32).ravel())
        try:
            return img, _save(img)
        except BaseException:
            bpy.data.images.remove(img)
            raise
    data = T.png16(values)
    if bpy.data.filepath:
        path = _free_path(name, ".png")
        with open(path, "wb") as f:
            f.write(data)
        img = bpy.data.images.load(path)
        img.name = name
        img.filepath = where = bpy.path.relpath(path)
    else:
        img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
        img.pack(data=data, data_len=len(data))
        img.source = "FILE"
        img.use_fake_user = True
        where = "packed into the .blend (Image > Save As to write it out)"
    img.colorspace_settings.name = space
    return img, where


def _save(img, blend=None, file_format="PNG") -> str:
    """Save the new image next to the .blend (textures/, a file name not taken yet), or pack it into an unsaved
    .blend (`blend`: the .blend's path, bpy.data.filepath by default). Where it went. A packed image gets a fake
    user: its pixels exist nowhere else, and Restore or a later transfer would leave it without one, so saving the
    .blend would drop it. `file_format`: PNG, or OPEN_EXR (for a float image)."""
    if not (bpy.data.filepath if blend is None else blend):
        img.pack()
        img.use_fake_user = True
        return "packed into the .blend (Image > Save As to write it out)"
    path = _free_path(img.name, ".exr" if file_format == "OPEN_EXR" else ".png")
    img.filepath_raw = path
    img.file_format = file_format
    img.save()
    img.filepath = bpy.path.relpath(path)
    return bpy.path.relpath(path)


def transfer(context, arm, sources, size: int, distance_mm: float, rings: int) -> dict:
    """Bake the sources' base colour onto the head of `arm`, put the result in its material. Returns what to
    report. Raises Refused, with nothing changed, when it can't."""
    head, mesh = FR._head_and_mesh(arm)
    if head is None:
        raise Refused(mesh)
    mat = head.active_material
    if mat is None:
        raise Refused(f"{head.name} has no material: assemble it with Materials on")
    from . import texture_marks as TM           # it reads this module
    if TM.preview_problem(mat):
        raise Refused(TM.preview_problem(mat))
    sources = [o for o in sources if o.type == "MESH" and o != head and o.parent != arm]
    if not sources:
        raise Refused("Select the source mesh(es) in the 3D Viewport: meshes that aren't this character's")
    for o in [head, *sources]:
        why = FR.not_shown(context, o)
        if why:
            raise Refused(why)
        if o.hide_get() or not o.visible_get():
            raise Refused(f"{o.name} is hidden: show it first")
    if context.mode != "OBJECT":
        raise Refused("Switch to Object Mode first")
    if _state(mat) == "broken":
        raise Refused(_broken(mat))
    _shown_base(mat)            # refuses a material it can't tell the base colour of
    weights, what = region_weights(head, mesh)
    if not weights.any():
        raise Refused(f"The {what} holds no vertex")
    region = T.feather(weights, MIO.edges(head.data), rings)

    unit = FR.metres_per_unit(context)
    reach = distance_mm / 1000.0 / unit             # Blender units
    state = _Scene(context)
    flat = []
    try:
        scene = context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        target, normals = _target(state, head)
        copies, used_slots = _source_copies(state, sources)
        cages = _cages(state, target, normals, reach)   # rays going out, rays going in
        holder = _emitting(state.made)              # the target's material for the bakes from the sources
        box = _box([target, *cages, *copies], reach)

        # where each texel's rays hit, and the texel itself: coverage is a hit within the Ray Distance of the head
        img = _new_image(state, "MFB Transfer Position (temporary)", size)
        _bake(state, target, [], img, _emitting(state.made, box=box))
        here = _read(state, img, rgb=True)
        island = here.max(axis=2) > 0
        painted = [list(o.data.materials) for o in copies]
        position = _emitting(state.made, box=box)
        for o in copies:
            _set_materials(o, position)
        far = []
        for cage in cages:
            img = _new_image(state, "MFB Transfer Hits (temporary)", size)
            _bake(state, target, copies, img, holder, cage, 2 * reach)
            hit = _read(state, img, rgb=True)
            far.append(np.where(_covered(here, hit, island, box[1], reach),
                                np.linalg.norm(hit - here, axis=2) * box[1], np.inf).astype(np.float32))
            del hit
        del here
        coverage = np.isfinite(far[0]) | np.isfinite(far[1])
        outside = far[0] <= far[1]                  # the nearer hit is the one going out
        del far

        cache = {}
        for o, mats, used in zip(copies, painted, used_slots):
            for i in used:                          # an unused slot's material is never read
                if mats[i] not in cache:
                    cache[mats[i]] = _emission_copy(mats[i], state.made, flat)
                o.data.materials[i] = cache[mats[i]]
        colour = None
        for cage, mine in zip(cages, (outside, ~outside)):
            if not (coverage & mine).any():         # no texel takes this side
                continue
            img = _new_image(state, "MFB Transfer Colour (temporary)", size)
            _bake(state, target, copies, img, holder, cage, 2 * reach)
            side = _read(state, img, rgb=True)
            colour = side if colour is None else np.where(mine[..., None], side, colour)
            del side
        if colour is None:
            colour = np.zeros((size, size, 3), np.float32)
        del outside

        attr = target.data.color_attributes.new(REGION_ATTR, "FLOAT_COLOR", "POINT")
        MIO.set_colours(attr, _rgba(region))
        img = _new_image(state, "MFB Transfer Region (temporary)", size)
        _bake(state, target, [], img, _emitting(state.made, attribute=attr.name))
        region_px = _read(state, img)

        base, base_what = _base_pixels(mat, size, size)
        rgb, stats = T.compose(colour, base, coverage.astype(np.float32), region_px, island)
        del colour, base, coverage, region_px
        rgb = T.pad(rgb, island, max(2, size // 256))
    finally:
        state.close()

    out = bpy.data.images.new(f"{mat.name}_transferred_basecolor", size, size, alpha=False)
    try:
        out.colorspace_settings.name = "sRGB"
        px = np.ones((size, size, 4), np.float32)
        px[..., :3] = T.linear_to_srgb(rgb)
        out.pixels.foreach_set(px.ravel())
        del px
        out.update()
        where = _save(out)
        _plug(mat, out)
    except Refused:
        bpy.data.images.remove(out)
        raise
    except (OSError, RuntimeError) as exc:
        bpy.data.images.remove(out)
        raise Refused(f"Couldn't save the transferred texture: {exc}") from exc
    return {"image": out.name, "where": where, "region": what, "base": base_what, "flat": flat, **stats}


def _set_materials(obj, mat):
    for i in range(len(obj.data.materials)):
        obj.data.materials[i] = mat


def _covered(here, hit, island, size, reach) -> np.ndarray:
    """Coverage, per texel: its ray hit a source (`hit`, the position bake from the sources, 0 for no hit) within
    `reach` of the texel itself (`here`); both positions are encoded in a cube of side `size`. The rays start at the
    head and run 2 x `reach`, so a hit farther than `reach` either way is dropped here."""
    return (hit.max(axis=2) > 0) & island & (np.linalg.norm(hit - here, axis=2) * size <= reach * (1 + 1e-3))


def _box(objs, reach) -> tuple:
    """(lowest corner, size) of a cube holding every point of these objects (in world space) and `reach` more, with
    room to spare: the position bakes' encoding."""
    pts = []
    for o in objs:
        co = MIO.positions(o.data, np.float64)
        pts.append(co @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation))
    pts = np.concatenate(pts)
    lo = pts.min(axis=0) - 2 * reach
    size = float((pts.max(axis=0) + 2 * reach - lo).max()) * 1.05
    return lo - 0.01 * size, size


def _rgba(values) -> np.ndarray:
    v = np.asarray(values, np.float32)
    out = np.ones((len(v), 4), np.float32)
    out[:, :3] = v[:, None]
    return out.ravel()


# --------------------------------------------------------------------------- operators


class MFB_OT_texture_transfer(bpy.types.Operator):
    """Bake the base colour of the selected meshes onto the head's UVs, into a new texture the head material shows
    (its base colour texture and wrinkle maps stay as they are). Each point takes the colour of the selected mesh
    nearest to it along its normal, outside or inside, within the Ray Distance and the face region (or the head's
    MFB Texture Region vertex group): elsewhere the head keeps its own base colour"""
    bl_idname = "mfb.expr_texture_transfer"
    bl_label = "Transfer Texture"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        st = XU._st(context)
        try:
            r = transfer(context, XU._arm(context), list(context.selected_objects), int(st.transfer_size),
                         st.transfer_distance_mm, st.transfer_feather)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.status = (f"Transferred onto {r['image']}: rays hit {r['uv_percent']:.1f}% of the head's UV area, "
                     f"{r['region_percent']:.1f}% of the {r['region']}; the rest is {r['base']}. Saved: {r['where']}")
        self.report({"INFO"}, st.status)
        if r["flat"]:
            self.report({"WARNING"}, f"No base colour found in {', '.join(r['flat'])}: its viewport colour was used")
        return {"FINISHED"}


class MFB_OT_texture_region(bpy.types.Operator):
    """Put the face region Transfer Texture uses into a vertex group on the head, MFB Texture Region, to paint it:
    while the group exists, its weights say where the transferred colour goes. Delete the group to go back to the
    face region"""
    bl_idname = "mfb.expr_texture_region"
    bl_label = "Region to Vertex Group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        head, mesh = FR._head_and_mesh(XU._arm(context))
        if head is None:
            self.report({"ERROR"}, mesh)
            return {"CANCELLED"}
        old = head.vertex_groups.get(REGION_GROUP)
        if old is not None:
            head.vertex_groups.remove(old)
        region = F.face_region(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs, mesh.faces)
        group = head.vertex_groups.new(name=REGION_GROUP)
        group.add(np.flatnonzero(region).tolist(), 1.0, "REPLACE")
        self.report({"INFO"}, f"{head.name}: {REGION_GROUP} holds the face region's {int(region.sum())} vertices")
        return {"FINISHED"}


class MFB_OT_texture_restore(bpy.types.Operator):
    """Show the head's own base colour again: remove the nodes Transfer Texture added to the head material and
    relink what it relinked. The transferred texture stays in the file"""
    bl_idname = "mfb.expr_texture_restore"
    bl_label = "Restore Base Colour"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        head, why = FR._head_and_mesh(XU._arm(context))
        if head is None:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        from .look import own_material
        mat = own_material(head)
        try:
            done = mat is not None and restore(mat)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not done:
            self.report({"ERROR"}, f"No transferred texture recorded on {head.name}'s material")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{mat.name}: base colour texture restored")
        return {"FINISHED"}


CLASSES = (MFB_OT_texture_transfer, MFB_OT_texture_region, MFB_OT_texture_restore)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

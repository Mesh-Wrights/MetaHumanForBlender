"""Garment Atlas (Bind to Body panel): pack the selected garments into one material, for Unreal.

Each material on a character is at least one more draw call in Unreal. Garment Atlas packs the UV islands of the
selected meshes into one square (core/atlas.py: even texels per metre of surface, `margin` texels apart, islands
turned to fit), and fills one image per map (base colour, normal, roughness, metallic, opacity) from the garments'
own textures, texel by texel: each atlas texel takes the garment's texture at the same point of its surface, read
in numpy, so the result is the same every time. One new material shows the images through a new UV map, `MFB Atlas`,
added last to each mesh. Export to Unreal writes that UV map first, on its copy of the mesh: Unreal's materials read
the first one.

What is read: a material whose surface is one Principled BSDF, each input either a plain value or an Image Texture
read through the mesh's UV map (the one it renders with), directly, through a Mapping node, or (roughness and
metallic packed in one image) through Separate Color; the normal through a tangent-space Normal Map node. Anything
else is refused by name. A tangent-space normal turns with its island, since the tangents follow the UVs.

Going back: each mesh records its slots (the object's own too), each face's slot and its active UV maps, and holds
its old materials (`PROP`), so they survive saving with no other user. Restore Materials puts them back and removes
the atlas UV map. Everything is read and worked out first; a refusal, or images that can't be saved, changes
nothing.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty

from . import bind
from . import meshio as MIO
from ..core import atlas as A
from ..core import texture as T
from .fit_report import metres_per_unit
from .texture_transfer import _active_output, _save

UV_NAME = "MFB Atlas"
PROP = "mfb_garment_atlas"      # on a packed mesh object: what Restore Materials puts back
MATERIAL = "MFB Garment Atlas"
MAX_UV_MAPS = 8                 # Blender's limit per mesh

# Modifiers that only move vertices (or weights, or normals): Export to Unreal writes the mesh without its
# modifiers, so the atlas is made without them too, and these change nothing it reads.
DEFORM_ONLY = {"ARMATURE", "CAST", "CLOTH", "COLLISION", "CORRECTIVE_SMOOTH", "CURVE", "DISPLACE", "HOOK",
               "LAPLACIANDEFORM", "LAPLACIANSMOOTH", "LATTICE", "MESH_DEFORM", "NORMAL_EDIT", "SHRINKWRAP",
               "SIMPLE_DEFORM", "SMOOTH", "SOFT_BODY", "SURFACE_DEFORM", "VERTEX_WEIGHT_EDIT", "VERTEX_WEIGHT_MIX",
               "VERTEX_WEIGHT_PROXIMITY", "WARP", "WAVE", "WEIGHTED_NORMAL"}

# (key, label, Principled BSDF input, kind for core.atlas.build, image suffix)
MAPS = (("base", "Base Color", "Base Color", "color", "basecolor"),
        ("normal", "Normal", "Normal", "normal", "normal"),
        ("roughness", "Roughness", "Roughness", "value", "roughness"),
        ("metallic", "Metallic", "Metallic", "value", "metallic"),
        ("opacity", "Opacity", "Alpha", "value", "opacity"))
LABEL = {k: label for k, label, *_ in MAPS}
SIZES = (("512", "512 px", ""), ("1024", "1024 px", ""), ("2048", "2048 px", ""), ("4096", "4096 px", ""))


class Refused(Exception):
    """Why the garments can't be packed or restored; nothing was changed."""


# --------------------------------------------------------------------------- the materials


def _from(mat, sock):
    """The output socket feeding an input, through reroutes, or None. Refused for a muted link or node on the way,
    or a loop."""
    seen = set()
    while sock.is_linked:
        link = sock.links[0]
        if link.is_muted:
            raise Refused(f"{mat.name}: the link into {sock.node.name}'s {sock.name} is muted: unmute or remove it")
        if not link.is_valid:
            raise Refused(f"{mat.name}: {sock.node.name}'s {sock.name} is fed through a loop of nodes")
        out = link.from_socket
        node = out.node
        if node.mute:
            raise Refused(f"{mat.name}: {node.name} is muted: unmute or remove it")
        if node.type != "REROUTE":
            return out
        if node.as_pointer() in seen:
            raise Refused(f"{mat.name}: {node.name} feeds itself through a loop of nodes")
        seen.add(node.as_pointer())
        sock = node.inputs[0]
    return None


def _bsdf(obj, mat):
    """The Principled BSDF the material's output shows. Refused for anything else."""
    nt = mat.node_tree
    out = _active_output(nt) if nt is not None else None
    if out is None:
        raise Refused(f"{obj.name}'s material {mat.name} has no Material Output: give it one with a Principled BSDF")
    src = _from(mat, out.inputs["Surface"])
    if src is None or src.node.type != "BSDF_PRINCIPLED":
        what = f"{src.node.name} ({src.node.bl_label})" if src is not None else "nothing"
        raise Refused(f"{obj.name}'s material {mat.name} shows {what}, not one Principled BSDF: Garment Atlas reads "
                      f"a Principled BSDF only")
    return src.node


def _mapping(mat, node) -> np.ndarray:
    """(2, 3) a Mapping node's transform of UVs (z = 0), as Blender applies it."""
    from mathutils import Euler, Matrix
    if node.vector_type not in ("POINT", "TEXTURE", "VECTOR"):
        raise Refused(f"{mat.name}: {node.name} maps {node.vector_type.title()}s, not texture coordinates")
    values = {}
    for name in ("Location", "Rotation", "Scale"):
        sock = node.inputs.get(name)
        if sock is None or not getattr(sock, "enabled", True):
            continue
        if _from(mat, sock) is not None:
            raise Refused(f"{mat.name}: {node.name}'s {name} is linked: Garment Atlas reads plain Mapping values")
        values[name] = tuple(sock.default_value)
    loc = values.get("Location", (0.0, 0.0, 0.0)) if node.vector_type != "VECTOR" else (0.0, 0.0, 0.0)
    m = Matrix.LocRotScale(loc, Euler(values.get("Rotation", (0.0, 0.0, 0.0)), "XYZ"),
                           values.get("Scale", (1.0, 1.0, 1.0)))
    if node.vector_type == "TEXTURE":
        try:
            m = m.inverted()
        except ValueError:
            raise Refused(f"{mat.name}: {node.name} scales by zero") from None
    a = np.array(m, np.float64)
    return np.array([[a[0, 0], a[0, 1], a[0, 3]], [a[1, 0], a[1, 1], a[1, 3]]])


def _image_source(obj, mat, out, uv_name: str, label: str) -> A.Source:
    """The Source of an Image Texture's output, read through the mesh's UV map `uv_name` (unlinked Vector, a UV Map
    node, Texture Coordinate's UV), maybe through a Mapping node."""
    node = out.node
    img = node.image
    where = f"{obj.name}'s material {mat.name}: {node.name} ({label})"
    if img is None:
        raise Refused(f"{where} has no image")
    if img.source not in ("FILE", "GENERATED"):
        raise Refused(f"{where} reads a {img.source.title()} image ({img.name}): Garment Atlas reads single images")
    if node.projection != "FLAT":
        raise Refused(f"{where} uses {node.projection.title()} projection: Garment Atlas reads Flat images")
    mapping = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vec = _from(mat, node.inputs["Vector"])
    if vec is not None and vec.node.type == "MAPPING":
        mapping = _mapping(mat, vec.node)
        inner = _from(mat, vec.node.inputs["Vector"])
        if inner is None:
            raise Refused(f"{where}: its Mapping node {vec.node.name} reads no coordinates: link it to a UV Map node")
        vec = inner
    if vec is not None:
        vn = vec.node
        if vn.type == "UVMAP":
            if vn.from_instancer or vn.uv_map not in ("", uv_name):
                raise Refused(f"{where} reads the UV map {vn.uv_map or 'of the instancer'}, not {uv_name}, the one "
                              f"{obj.name} renders with: Garment Atlas packs one UV map per mesh")
        elif not (vn.type == "TEX_COORD" and vec.identifier == "UV" and not vn.from_instancer):
            raise Refused(f"{where} reads {vn.name}'s {vec.name}, not the UV map: Garment Atlas reads images mapped "
                          f"by UVs")
    return A.Source(image=img.name_full, mapping=mapping, extension=node.extension,
                    closest=node.interpolation == "Closest")


def _source(obj, mat, bsdf, key: str, uv_name: str) -> A.Source:
    """What a material gives the map `key`: a plain value or an image. Refused, naming the node, for anything
    else."""
    _, label, inp_name, kind, _ = next(m for m in MAPS if m[0] == key)
    inp = bsdf.inputs[inp_name]
    out = _from(mat, inp)
    if out is None:
        if kind == "normal":
            return A.Source(value=(0.0, 0.0, 1.0))
        v = inp.default_value
        return A.Source(value=tuple(v) if hasattr(v, "__len__") else (float(v),) * 3)
    node = out.node
    where = f"{obj.name}'s material {mat.name}"
    if kind == "normal":
        if node.type != "NORMAL_MAP":
            raise Refused(f"{where}: its Normal comes from {node.name} ({node.bl_label}), not a Normal Map node: "
                          f"Garment Atlas reads tangent-space normal maps")
        if node.space != "TANGENT":
            raise Refused(f"{where}: {node.name} is in {node.space.title()} space: Garment Atlas reads Tangent Space "
                          f"normal maps (they turn with the islands)")
        if node.uv_map not in ("", uv_name):
            raise Refused(f"{where}: {node.name} reads the UV map {node.uv_map}, not {uv_name}")
        if _from(mat, node.inputs["Strength"]) is not None:
            raise Refused(f"{where}: {node.name}'s Strength is linked: Garment Atlas reads a plain Strength")
        col = _from(mat, node.inputs["Color"])
        if col is None:
            return A.Source(value=(0.0, 0.0, 1.0))
        if col.node.type != "TEX_IMAGE" or col.identifier != "Color":
            raise Refused(f"{where}: {node.name}'s Color comes from {col.node.name} ({col.node.bl_label}), not an "
                          f"image's Color")
        src = _image_source(obj, mat, col, uv_name, label)
        src.strength = float(node.inputs["Strength"].default_value)
        return src
    if node.type == "RGB":
        return A.Source(value=tuple(out.default_value))
    if node.type == "VALUE":
        return A.Source(value=(float(out.default_value),) * 3)
    if node.type == "TEX_IMAGE":
        src = _image_source(obj, mat, out, uv_name, label)
        src.channel = "a" if out.identifier == "Alpha" else ("rgb" if kind == "color" else "value")
        return src
    if node.type == "SEPARATE_COLOR" and node.mode == "RGB" and kind == "value":
        col = _from(mat, node.inputs["Color"])
        channel = {"Red": "r", "Green": "g", "Blue": "b"}[out.identifier]
        if col is None:
            v = node.inputs["Color"].default_value
            return A.Source(value=(float(v["rgb".index(channel)]),) * 3)
        if col.node.type == "TEX_IMAGE" and col.identifier == "Color":
            src = _image_source(obj, mat, col, uv_name, label)
            src.channel = channel
            return src
        node = col.node
    raise Refused(f"{where}: its {label} comes from {node.name} ({node.bl_label}): Garment Atlas reads image "
                  f"textures and plain values. Bake that input to an image first")


# --------------------------------------------------------------------------- the garments


def _modifier_refusal(obj) -> str:
    changing = [m.name for m in obj.modifiers if (m.show_viewport or m.show_render) and m.type not in DEFORM_ONLY]
    if changing:
        return (f"{obj.name} has modifiers that change its faces, UVs or materials ({', '.join(changing)}): Export to "
                f"Unreal writes the mesh without them, so apply them first (or remove them)")
    return ""


def refusal(obj) -> str:
    """Why `obj` can't be packed, or ""."""
    if obj.type != "MESH":
        return f"{obj.name} isn't a mesh"
    if bind._is_character_mesh(obj):
        return f"{obj.name} is a mesh of a character: its materials and UVs belong to the MetaHuman"
    if obj.library or obj.data.library:
        return f"{obj.name} is linked from another file"
    others = [o.name for o in bpy.data.objects if o.data == obj.data and o != obj]
    if others:
        return (f"{obj.name} shares its mesh with {', '.join(others)}: make it single user "
                "(Object > Relations > Make Single User)")
    if PROP in obj:
        return f"{obj.name} is packed already: click Restore Materials first, then pack the garments together again"
    me = obj.data
    if not len(me.polygons):
        return f"{obj.name} has no faces"
    if not len(me.uv_layers):
        return f"{obj.name} has no UV map: unwrap it first"
    if len(me.uv_layers) >= MAX_UV_MAPS:
        return f"{obj.name} has {len(me.uv_layers)} UV maps, the most a mesh can have: delete one for the atlas's"
    if me.uv_layers.get(UV_NAME) is not None:
        return f"{obj.name} already has a UV map named {UV_NAME}: rename or delete it"
    if not len(obj.material_slots):
        return f"{obj.name} has no material"
    return _modifier_refusal(obj)


def _render_uv(me):
    return next((l for l in me.uv_layers if l.active_render), me.uv_layers[0])


@dataclass
class Garment:
    obj: object
    slots: list                      # the material slots its faces use
    sources: dict                    # {slot: {map key: Source}}
    images: dict                     # {image key: bpy image}
    see_through: bool
    verts: np.ndarray = field(repr=False, default=None)
    loops: np.ndarray = field(repr=False, default=None)
    uv: np.ndarray = field(repr=False, default=None)
    slot: np.ndarray = field(repr=False, default=None)
    area: np.ndarray = field(repr=False, default=None)


def _read(context, obj, keys) -> Garment:
    """A garment's triangles (vertex numbers, UV corners in the UV map it renders with, slot, area in m²) and what
    its materials give each map. Refused when it can't be packed."""
    why = refusal(obj)
    if why:
        raise Refused(why)
    me = obj.data
    uv_layer = _render_uv(me)
    me.calc_loop_triangles()
    lt = me.loop_triangles
    verts = MIO.read(lt, "vertices", 3, np.int64)
    loops = MIO.read(lt, "loops", 3, np.int64)
    poly = MIO.read(lt, "polygon_index", 1, np.int64)
    face_slot = MIO.read(me.polygons, "material_index", 1, np.int64)
    slot = face_slot[poly]
    uv = MIO.read(uv_layer.data, "uv", 2, np.float64)[loops]
    mw = np.array(obj.matrix_world, np.float64)
    co = MIO.positions(me, np.float64) @ mw[:3, :3].T + mw[:3, 3]
    area = A.surface_areas(co[verts]) * metres_per_unit(context) ** 2
    used = sorted(set(slot.tolist()))
    sources, images, see_through = {}, {}, False
    for i in used:
        mat = obj.material_slots[i].material if i < len(obj.material_slots) else None
        if mat is None:
            raise Refused(f"{obj.name} has faces without a material (slot {i + 1}): give them one")
        bsdf = _bsdf(obj, mat)
        sources[i] = {}
        for key, *_ in MAPS:
            try:
                src = _source(obj, mat, bsdf, key, uv_layer.name)
            except Refused:
                if key in keys:
                    raise
                src = None                  # a map left out: what it holds only goes into the report
            sources[i][key] = src
            if key in keys and src.image is not None:
                images[src.image] = next(im for im in bpy.data.images if im.name_full == src.image)
        alpha = sources[i]["opacity"]
        see_through |= alpha is None or alpha.image is not None or alpha.value[0] < 1.0
    return Garment(obj, used, sources, images, see_through, verts, loops, uv, slot, area)


def _pixels(img) -> np.ndarray:
    """(h, w, 4) an image's texels, linear as a shader reads them: an 8-bit sRGB image decoded, data and float
    images as they are."""
    w, h = img.size
    if not w or not h:
        raise Refused(f"{img.name} has no pixels (its file is missing?)")
    cs = img.colorspace_settings
    raw = img.is_float or cs.is_data or cs.name == "Non-Color" or cs.name.startswith("Linear")
    if not raw and cs.name != "sRGB":
        raise Refused(f"{img.name} is in {cs.name} colour: Garment Atlas reads sRGB, linear and Non-Color images")
    ch = img.channels
    px = np.empty(w * h * ch, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, ch)
    out = np.ones((h, w, 4), np.float32)
    if ch >= 3:
        out[..., :3] = px[..., :3]
    else:
        out[..., :3] = px[..., :1]
    if ch == 4:
        out[..., 3] = px[..., 3]
    elif ch == 2:
        out[..., 3] = px[..., 1]
    del px
    if not raw:
        out[..., :3] = T.srgb_to_linear(out[..., :3])
    return out


# --------------------------------------------------------------------------- packing


@dataclass
class Result:
    material: object
    garments: list
    left_out: list
    dropped: list
    detail: list                     # (garment name, texels per metre before, after) for those losing over half
    islands: int
    used: float
    where: str
    size: int


def _default(key, sources) -> tuple:
    """The plain value the atlas material gives an input whose map is off: the garments' value when they all agree,
    else Principled's default."""
    values = {tuple(round(float(x), 6) for x in s.value[:3]) for s in sources if s is not None and s.value is not None}
    images = any(s is None or s.image is not None for s in sources)
    if len(values) == 1 and not images:
        return values.pop()
    return {"roughness": (0.5,) * 3, "metallic": (0.0,) * 3, "opacity": (1.0,) * 3}.get(key, (0.0, 0.0, 1.0))


def pack(context, objects, size: int = 2048, maps=("base", "normal", "roughness"), margin: int = 8,
         keep_stacked: bool = False, directx: bool = True, progress=None) -> Result:
    """Pack `objects` (meshes) into one atlas material. Raises Refused, changing nothing, when it can't."""
    if context.mode != "OBJECT":
        raise Refused("Switch to Object Mode first")
    maps = ["base"] + [k for k, *_ in MAPS[1:] if k in maps]
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes:
        raise Refused("Select the garments to pack (meshes)")
    garments = [_read(context, o, list(maps)) for o in meshes]
    left_out = []
    if "opacity" not in maps:
        left_out = [g.obj.name for g in garments if g.see_through]
        garments = [g for g in garments if not g.see_through]
    if not garments:
        raise Refused(f"Every selected garment is see-through ({', '.join(left_out)}): tick Opacity to pack them")
    defaults = {k: _default(k, [g.sources[i][k] for g in garments for i in g.slots]) for k, *_ in MAPS
                if k not in maps}
    dropped = []
    for key, label, _, kind, _ in MAPS:
        if key in maps or key == "opacity":
            continue
        want = (0.0, 0.0, 1.0) if kind == "normal" else defaults[key]
        for g in garments:
            if any(s is None or s.image is not None or tuple(round(float(x), 6) for x in s.value[:3]) != want
                   for s in (g.sources[i][key] for i in g.slots)):
                dropped.append(f"{label} of {g.obj.name}")
    step = progress or (lambda x: None)
    step(0.05)

    # every triangle of every garment, and a source number per (garment, slot)
    keys, offset, parts = [], 0, {"verts": [], "uv": [], "area": [], "key": []}
    for gi, g in enumerate(garments):
        idx = {s: len(keys) + n for n, s in enumerate(g.slots)}
        keys += [(gi, s) for s in g.slots]
        parts["verts"].append(g.verts + offset)
        offset += len(g.obj.data.vertices)
        parts["uv"].append(g.uv)
        parts["area"].append(g.area)
        parts["key"].append(np.array([idx[s] for s in g.slot.tolist()], np.int64))
    verts, uv = np.concatenate(parts["verts"]), np.concatenate(parts["uv"])
    area, tri_key = np.concatenate(parts["area"]), np.concatenate(parts["key"])
    tri_garment = np.concatenate([np.full(len(g.verts), gi) for gi, g in enumerate(garments)])
    island = A.islands(verts, uv)
    group = A.stacked(island, tri_key, uv) if keep_stacked else island
    try:
        packing = A.pack(group, uv, area, margin / size)
    except ValueError as exc:
        why = ("their UVs have no area: unwrap them first" if "UV" in str(exc)
               else f"a margin of {margin} px leaves no room in {size} px: lower it")
        raise Refused(f"Can't pack {', '.join(g.obj.name for g in garments)}: {why}") from None
    new_uv = packing.apply(group, uv)
    step(0.15)
    owner = A.rasterize(new_uv, size)
    inside = owner >= 0
    step(0.25)

    # the texel density each garment's images give, before and after
    detail = []
    for gi, g in enumerate(garments):
        worst = None
        for i in g.slots:
            src = next((g.sources[i][k] for k in maps if g.sources[i][k].image is not None), None)
            if src is None:
                continue
            at = g.slot == i
            img = g.images[src.image]
            texels = A.uv_areas(g.uv[at]) * abs(float(np.linalg.det(src.mapping[:, :2]))) * img.size[0] * img.size[1]
            before = A.texels_per_length(texels, g.area[at])
            after = packing.scale * size
            if before > 0 and (worst is None or after / before < worst[2] / worst[1]):
                worst = (g.obj.name, before, after)
        if worst is not None and worst[2] < 0.5 * worst[1]:
            detail.append(worst)

    # the maps, one at a time (each map's source images are read, used and let go)
    pad = max(int(margin), 2)
    pixels = {}
    for n, key in enumerate(maps):
        kind = next(m[3] for m in MAPS if m[0] == key)
        sources = [garments[gi].sources[s][key] for gi, s in keys]
        images = {}
        for gi, s in keys:
            src = garments[gi].sources[s][key]
            if src.image is not None and src.image not in images:
                images[src.image] = A.mips(_pixels(garments[gi].images[src.image]))
        default = (0.0, 0.0, 0.0) if kind == "color" else None
        values = A.build(kind, owner, group, tri_key, packing, sources, images, size, default)
        del images
        values = T.pad(values, inside, pad)
        if kind == "normal":
            values = A.encode_normals(A._unit(values), directx)
        elif kind == "color":
            values = T.linear_to_srgb(values)
        else:
            values = np.repeat(np.clip(values, 0.0, 1.0), 3, axis=2)
        pixels[key] = values.astype(np.float32)
        step(0.25 + 0.6 * (n + 1) / len(maps))

    # nothing is changed above this line
    mat, made = _write(pixels, directx, defaults)
    where = made
    token = uuid.uuid4().hex[:12]
    for gi, g in enumerate(garments):
        _apply(g, mat, new_uv[tri_garment == gi], token)
    step(1.0)
    return Result(mat, [g.obj for g in garments], left_out, dropped, detail, int(group.max()) + 1,
                  packing.used, where, size)


def _write(pixels, directx: bool, defaults) -> tuple:
    """The atlas images, saved, and the material showing them. Refused, with what was made removed, when an image
    can't be saved."""
    mat = bpy.data.materials.new(MATERIAL)
    images, where = {}, ""
    try:
        for key, *_, suffix in MAPS:
            if key not in pixels:
                continue
            px = pixels[key]
            size = px.shape[0]
            img = bpy.data.images.new(f"{mat.name}_{suffix}", size, size, alpha=False)
            images[key] = img
            img.colorspace_settings.name = "sRGB" if key == "base" else "Non-Color"
            rgba = np.ones((size, size, 4), np.float32)
            rgba[..., :3] = px
            img.pixels.foreach_set(rgba.ravel())
            del rgba
            img.update()
            where = _save(img)
    except (OSError, RuntimeError) as exc:
        for img in images.values():
            bpy.data.images.remove(img)
        bpy.data.materials.remove(mat)
        raise Refused(f"Couldn't save the atlas images ({exc}): nothing was changed") from exc
    _build_material(mat, images, directx, defaults)
    where = where.replace("\\", "/")
    return mat, where.rsplit("/", 1)[0] if where.startswith("//") else where


def _build_material(mat, images, directx: bool, defaults) -> None:
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    uvmap = nt.nodes.new("ShaderNodeUVMap")
    uvmap.uv_map = UV_NAME
    uvmap.location = (-900, 0)
    y = 300
    for key, label, inp, kind, _ in MAPS:
        img = images.get(key)
        if img is None:
            if key in defaults and kind != "normal":
                v = defaults[key]
                sock = bsdf.inputs[inp]
                sock.default_value = (*v[:3], 1.0) if kind == "color" else float(v[0])
            continue
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = tex.label = f"Atlas {label}"
        tex.image = img
        tex.location = (-600, y)
        y -= 300
        nt.links.new(uvmap.outputs["UV"], tex.inputs["Vector"])
        if kind == "normal":
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.space = "TANGENT"
            nm.uv_map = UV_NAME
            nm.location = (-200, y + 300)
            colour = tex.outputs["Color"]
            if directx:                                 # the image is green down, for Unreal: flip it back here
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                inv = nt.nodes.new("ShaderNodeMath")
                inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0
                comb = nt.nodes.new("ShaderNodeCombineColor")
                sep.name, inv.name, comb.name = "Atlas Normal Green", "Atlas Normal Flip Green", "Atlas Normal OpenGL"
                sep.location, inv.location, comb.location = (-400, y + 100), (-300, y + 100), (-300, y + 300)
                nt.links.new(colour, sep.inputs["Color"])
                nt.links.new(sep.outputs["Green"], inv.inputs[1])
                nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
                nt.links.new(inv.outputs[0], comb.inputs["Green"])
                nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
                colour = comb.outputs["Color"]
            nt.links.new(colour, nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs[inp])


def _apply(g: Garment, mat, tri_uv, token: str) -> None:
    """Record the garment's slots, faces' slots and UV maps on it, then give it the atlas: one slot, the atlas UV map
    (active, and the one it renders with)."""
    obj, me = g.obj, g.obj.data
    slots = {}
    for i, slot in enumerate(obj.material_slots):
        rec = {"link": slot.link}
        if i < len(me.materials) and me.materials[i] is not None:
            rec["data"] = me.materials[i]
        if slot.link == "OBJECT" and slot.material is not None:
            rec["object"] = slot.material
        slots[str(i)] = rec
    record = {"token": token, "material": mat, "faces": len(me.polygons), "slot_count": len(obj.material_slots),
              "slots": slots, "face_slots": MIO.read(me.polygons, "material_index", 1, np.int32).tolist(),
              "uv_active": me.uv_layers.active.name if me.uv_layers.active else "",
              "uv_render": _render_uv(me).name}
    for slot in obj.material_slots:
        if slot.link == "OBJECT":
            slot.material = None
            slot.link = "DATA"
    me.materials.clear()
    me.materials.append(mat)
    MIO.write(me.polygons, "material_index", np.zeros(len(me.polygons), np.int32), np.int32)
    layer = me.uv_layers.new(name=UV_NAME, do_init=False)
    per_loop = np.zeros((len(me.loops), 2), np.float32)
    per_loop[g.loops.ravel()] = np.asarray(tri_uv, np.float32).reshape(-1, 2)
    MIO.write(layer.data, "uv", per_loop)
    me.uv_layers.active = layer
    layer.active_render = True
    record["uv_atlas"] = layer.name
    obj[PROP] = record
    me.update()


# --------------------------------------------------------------------------- going back


def record(obj):
    rec = obj.get(PROP) if obj.type == "MESH" else None
    return rec if hasattr(rec, "keys") and "slots" in rec.keys() else None


def uv_name(rec) -> str:
    """The atlas UV map's name, of a mesh's record."""
    return str(rec.get("uv_atlas", UV_NAME))


def lods_note(objects) -> str:
    """What to do about the LODs of garments whose materials just changed: they keep those they were made with; or
    ""."""
    from .garment_lod import copies_of
    names = [o.name for o in objects if copies_of(o)]
    return f"The LODs of {', '.join(names)} keep the old materials: click Make Garment LODs again" if names else ""


def _old_slots(obj, rec) -> None:
    """Give a packed mesh back its slots and their materials."""
    me, slots, n = obj.data, rec["slots"], int(rec["slot_count"])
    for slot in obj.material_slots:
        if slot.link == "OBJECT":
            slot.material = None
            slot.link = "DATA"
    me.materials.clear()
    for i in range(n):
        me.materials.append(slots[str(i)].get("data") if str(i) in slots else None)
    for i in range(n):
        s = slots.get(str(i))
        if s is not None and s.get("link") == "OBJECT":
            obj.material_slots[i].link = "OBJECT"
            obj.material_slots[i].material = s.get("object")


def unpack_slots(obj) -> bool:
    """For a tool about to make a packed mesh anew: give the object its old slots back and forget the atlas, whose UV
    map the new mesh won't have. False when it isn't packed."""
    rec = record(obj)
    if rec is None:
        return False
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    _old_slots(obj, rec)
    del obj[PROP]
    return True


def restore(obj) -> list[str]:
    """Give a packed mesh back its slots, faces' slots and UV maps, and remove the atlas UV map. Returns notes on
    what couldn't be given back exactly. Raises Refused, changing nothing, when its faces changed since."""
    rec = record(obj)
    if rec is None:
        raise Refused(f"{obj.name} isn't packed by Garment Atlas")
    me = obj.data
    if len(me.polygons) != int(rec["faces"]) or len(rec["face_slots"]) != len(me.polygons):
        raise Refused(f"{obj.name}'s faces changed since it was packed: their old materials can't be given back. "
                      "Undo the change first")
    others = [o.name for o in bpy.data.objects if o.data == me and o != obj]
    if others:
        raise Refused(f"{obj.name} shares its mesh with {', '.join(others)} now: make it single user first")
    notes = []
    _old_slots(obj, rec)
    MIO.write(me.polygons, "material_index", np.array(rec["face_slots"], np.int32), np.int32)
    atlas = me.uv_layers.get(uv_name(rec))
    if atlas is not None:
        me.uv_layers.remove(atlas)
    for key, what in (("uv_active", "active"), ("uv_render", "render")):
        layer = me.uv_layers.get(str(rec.get(key, "")))
        if layer is None:
            notes.append(f"{obj.name}'s UV map {rec.get(key)} is gone")
            continue
        if what == "active":
            me.uv_layers.active = layer
        else:
            layer.active_render = True
    del obj[PROP]
    me.update()
    return notes


def atlas_first(src, me) -> bool:
    """On Export to Unreal's copy `me` of a packed mesh `src`, put the atlas UV map first (and make it the one it
    renders with): Unreal's materials read the first. True when it moved."""
    from .garment_lod import lod_record, source_of
    lod = lod_record(src)                                  # a LOD copy has the garment's UV maps, not its record
    name = str(lod.get("uv_atlas", "")) if lod is not None else ""
    if not name:                                           # (one made by an earlier version hasn't the name either)
        rec = record(source_of(src) or src)
        name = uv_name(rec) if rec is not None else ""
    if not name or me.uv_layers.get(name) is None or me.uv_layers[0].name == name:
        return False
    layers = [(l.name, MIO.read(l.data, "uv", 2)) for l in me.uv_layers]
    active = me.uv_layers.active.name if me.uv_layers.active else name
    layers.sort(key=lambda nl: nl[0] != name)              # stable: the others keep their order
    while len(me.uv_layers):
        me.uv_layers.remove(me.uv_layers[0])
    for n, uv in layers:
        layer = me.uv_layers.new(name=n, do_init=False)
        MIO.write(layer.data, "uv", uv)
    me.uv_layers.active = me.uv_layers.get(active) or me.uv_layers[0]
    me.uv_layers[0].active_render = True
    return True


# --------------------------------------------------------------------------- operators


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


class MFB_OT_garment_atlas(bpy.types.Operator):
    """Pack the selected garments into one material for Unreal: their UV islands into one square, their textures
    into one set of images. Each keeps its own mesh; Restore Materials puts the old materials back"""
    bl_idname = "mfb.garment_atlas"
    bl_label = "Garment Atlas"
    bl_options = {"REGISTER", "UNDO"}

    size: EnumProperty(name="Atlas Size", items=SIZES, default="2048",
                       description="The atlas images' width and height, in texels")
    normal: BoolProperty(name="Normal", default=True, description="Pack the tangent-space normal maps")
    roughness: BoolProperty(name="Roughness", default=True)
    metallic: BoolProperty(name="Metallic", default=False)
    opacity: BoolProperty(
        name="Opacity", default=False,
        description="Pack the garments' opacity too. Off: see-through garments are left out and named, since one of "
                    "them would make the whole atlas material masked or translucent in Unreal, which costs more")
    margin: IntProperty(name="Margin", default=8, min=0, max=64, subtype="PIXEL",
                        description="Texels between islands, so filtering and mipmaps don't blend them")
    keep_stacked: BoolProperty(
        name="Keep Stacked Islands", default=False,
        description="Islands of one mesh and one material slot that lie over each other in the UVs (the halves of a "
                    "mirrored garment) stay together and keep sharing their texels. Off: every island gets its own")
    directx: BoolProperty(
        name="Normal Map for Unreal", default=True,
        description="Write the normal map green down (DirectX), as Unreal reads it. The atlas material flips it "
                    "back for Blender")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        layout = self.layout
        n = sum(1 for o in context.selected_objects if o.type == "MESH")
        layout.label(text=f"{_count(n, 'mesh')} selected", icon="MESH_DATA")
        layout.use_property_split = True
        layout.prop(self, "size")
        col = layout.column(heading="Maps")
        col.label(text="Base Color (always)")
        col.prop(self, "normal")
        col.prop(self, "roughness")
        col.prop(self, "metallic")
        col.prop(self, "opacity")
        layout.prop(self, "margin")
        layout.prop(self, "keep_stacked")
        sub = layout.row()
        sub.enabled = self.normal
        sub.prop(self, "directx")

    def execute(self, context):
        maps = [k for k in ("normal", "roughness", "metallic", "opacity") if getattr(self, k)]
        wm = context.window_manager
        wm.progress_begin(0.0, 1.0)
        try:
            r = pack(context, list(context.selected_objects), int(self.size), ["base"] + maps, self.margin,
                     self.keep_stacked, self.directx, progress=wm.progress_update)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed" if "nothing was changed" not in str(e) else str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        self.report({"INFO"}, message(r))
        for w in warnings(r):
            self.report({"WARNING"}, w)
        return {"FINISHED"}


def message(r: Result) -> str:
    return (f"Packed {_count(len(r.garments), 'garment')} ({_count(r.islands, 'island')}) into {r.material.name}, "
            f"{r.size} px, {r.used:.0%} of it covered. Saved: {r.where}")


def warnings(r: Result) -> list[str]:
    out = []
    if r.left_out:
        out.append(f"Left out, see-through: {', '.join(r.left_out)} (tick Opacity to pack them)")
    if r.dropped:
        out.append(f"Not in the atlas (map off): {', '.join(r.dropped)}")
    if r.detail:
        out.append("Less than half the detail: " + "; ".join(
            f"{name} ({after:,.0f} texels per metre, instead of {before:,.0f})" for name, before, after in r.detail)
            + ". Pick a larger Atlas Size, or pack fewer garments together")
    lods = lods_note(r.garments)
    if lods:
        out.append(lods)
    return out


class MFB_OT_garment_atlas_restore(bpy.types.Operator):
    """Give the selected packed garments their old materials, slots and UV maps back, and remove the atlas UV map.
    The atlas material and images stay in the file"""
    bl_idname = "mfb.garment_atlas_restore"
    bl_label = "Restore Materials"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        packed = [o for o in context.selected_objects if record(o) is not None]
        if not packed:
            self.report({"ERROR"}, "Select garments packed with Garment Atlas")
            return {"CANCELLED"}
        for o in packed:                                     # check every one before changing any
            me = o.data
            if len(me.polygons) != int(record(o)["faces"]):
                self.report({"ERROR"}, f"{o.name}'s faces changed since it was packed: their old materials can't be "
                                       "given back. Undo the change first. Nothing was changed")
                return {"CANCELLED"}
            if any(x.data == me and x != o for x in bpy.data.objects):
                self.report({"ERROR"}, f"{o.name} shares its mesh now: make it single user first. Nothing was changed")
                return {"CANCELLED"}
        notes = []
        for o in packed:
            notes += restore(o)
        lods = lods_note(packed)
        notes += [lods] if lods else []
        self.report({"WARNING"} if notes else {"INFO"},
                    "; ".join([f"Restored the materials of {', '.join(o.name for o in packed)}"] + notes))
        return {"FINISHED"}


def draw_panel(layout, context) -> None:
    """Garment Atlas and Restore Materials, in the Bind to Body panel."""
    selected = [o for o in context.selected_objects if o.type == "MESH"]
    row = layout.row(align=True)
    sub = row.row(align=True)
    sub.enabled = any(not bind._is_character_mesh(o) for o in selected)
    sub.operator(MFB_OT_garment_atlas.bl_idname, icon="TEXTURE")
    sub = row.row(align=True)
    sub.enabled = any(record(o) is not None for o in selected)
    sub.operator(MFB_OT_garment_atlas_restore.bl_idname, text="Restore", icon="LOOP_BACK")


CLASSES = (MFB_OT_garment_atlas, MFB_OT_garment_atlas_restore)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

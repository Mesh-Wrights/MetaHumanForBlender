"""Unreal Look (Character Assembler -> Unreal Look): preview a character's skin, eyes and hair close to how Unreal
shows them, and light the scene with setups like Unreal's. The settings and the maths are in core/look.py, with what is
known about Unreal's MetaHuman materials and what is approximated.

Turning the look on swaps preview materials into the material slots of the character's meshes (the parts the
Character Assembler built: skin, teeth, eyes, lashes, and the see-through eye shell, eye edge, cartilage and saliva)
and of the hair curves on it. Each object records what each slot held (`mfb_look_slots`: the material put there and
the one it replaced), so turning it off gives every slot its own material back, unless the slot was changed since:
then the new material stays. The skin starts from the Character Assembler's skin material (materials.build_skin: the
same textures and wrinkle maps) and adds what the look needs: scattering at the size of skin, two specular lobes,
a light sheen, and the cavity map on the specular and roughness.

A light setup (Studio, Outdoor, Dark) replaces the scene's world and adds lights in a collection of its own, and
shows the scene through Blender's ACES view (Unreal's tonemapper matches ACES). The scene records what it replaced
(`mfb_look_lights`); Scene Lights gives it back and removes what the setup added. Everything here is one undo step
per click.
"""
from __future__ import annotations

from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from mathutils import Vector

from ..core import look as L
from ..dna.reader import DNAError, read_dna
from . import materials as M
from . import rig

PROP_TEXTURES = "mfb_textures"   # the character's root collection (assemble.py): its textures folder
PROP_ON = "mfb_unreal_look"      # the root collection, while the look is on
PROP_SLOTS = "mfb_look_slots"    # object: {"root", "put": {slot: material}, "saved": {slot: material}, "added": n}
PROP_KIND = "mfb_look_material"  # material: the kind of preview material it is (skin, eye, hair...)
PROP_SCENE = "mfb_look_lights"   # scene: the light setup and what it replaced
SUFFIX = "UnrealLook"
LIGHTS_NAME = "MFB Unreal Look Lights"
SCENE_LIGHTS = "SCENE"

_maps_cache: dict[str, list[str]] = {}


# --------------------------------------------------------------------------- the character


def characters(scene) -> list[bpy.types.Collection]:
    """The assembled characters in a scene: the root collections the Character Assembler made."""
    return [c for c in scene.collection.children_recursive if PROP_TEXTURES in c]


def is_on(root) -> bool:
    return bool(root.get(PROP_ON))


def part_meshes(root) -> list[bpy.types.Object]:
    """The character's own meshes the look shades: MetaHuman parts by their DNA mesh name, not meshes bound to it."""
    return [o for o in root.all_objects if o.type == "MESH" and not o.get(rig.PROP_BOUND)
            and L.kind_of(o.data.name) is not None]


def hair_objects(root, scene) -> list[bpy.types.Object]:
    """Hair curves on the character: Curves objects in its collections, or whose surface or parent is one of its
    objects."""
    own = {o.as_pointer() for o in root.all_objects}
    found = []
    for o in scene.objects:
        if o.type != "CURVES":
            continue
        surface = getattr(o.data, "surface", None)
        if (o.as_pointer() in own or (surface is not None and surface.as_pointer() in own)
                or (o.parent is not None and o.parent.as_pointer() in own)):
            found.append(o)
    return found


def units_per_metre(obj, scene) -> float:
    """Scene units per metre of the character: 1 assembled in metres, 100 in centimetres."""
    arm = obj.parent if obj.parent is not None and obj.parent.type == "ARMATURE" else None
    if arm is not None and rig.PROP_METRES in arm:
        return 1.0 if arm[rig.PROP_METRES] else 100.0
    scale = scene.unit_settings.scale_length
    return round(1.0 / scale) if scale > 0 else 1.0


def _map_names(head) -> list[str]:
    """The head DNA's animated (wrinkle) map names, for the wrinkle blend; [] when the DNA can't be read."""
    arm = head.parent
    if not head.get("mfb_wrinkles") or arm is None or arm.type != "ARMATURE":
        return []
    try:
        path = rig.head_dna_path(arm)
    except KeyError:
        return []
    if path not in _maps_cache:
        try:
            _maps_cache[path] = list(read_dna(path, geometry=False).definition.animated_map_names)
        except (OSError, DNAError):
            return []
    return _maps_cache[path]


def texture_finder(root) -> M.TextureFinder:
    textures = bpy.path.abspath(root.get(PROP_TEXTURES, "") or "")
    extra = Path(textures).parent / "SourceAssets" if textures and Path(textures).name.lower() == "maps" else None
    return M.TextureFinder(textures, str(extra) if extra and extra.is_dir() else "")


def head_target(root, scene) -> Vector:
    """Where the lights aim: the face root joint, else near the top of the character's meshes."""
    for o in root.all_objects:
        if o.type == "ARMATURE" and rig.FACE_ROOT in o.data.bones:
            return o.matrix_world @ o.data.bones[rig.FACE_ROOT].head_local
    pts = [o.matrix_world @ Vector(c) for o in part_meshes(root) for c in o.bound_box]
    if not pts:
        return Vector((0.0, 0.0, 1.5))
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    upm = units_per_metre(part_meshes(root)[0], scene)
    return Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z - 0.12 * upm))


# --------------------------------------------------------------------------- the preview materials


def _principled(mat):
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _set(node, name, value):
    if name in node.inputs and not node.inputs[name].is_linked:
        node.inputs[name].default_value = value


def _named(node, name, value):
    """Set an input found by its name (some sockets' identifiers differ from their names)."""
    sock = next((i for i in node.inputs if i.name == name), None)
    if sock is not None:
        sock.default_value = value


def _map_range(nt, src, lo, hi, x, y, to_min, to_max, interp="LINEAR"):
    node = nt.nodes.new("ShaderNodeMapRange")
    node.location = (x, y)
    node.interpolation_type = interp
    node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = lo, hi
    node.inputs["To Min"].default_value, node.inputs["To Max"].default_value = to_min, to_max
    nt.links.new(src, node.inputs["Value"])
    return node.outputs["Result"]


def _mark(mat, kind):
    mat[PROP_KIND] = kind
    mat.use_fake_user = False
    return mat


def build_skin(name, finder, prefix, map_names, upm) -> bpy.types.Material:
    """The Character Assembler's skin (base colour, wrinkle maps, normal, cavity) with the look's settings."""
    mat = M.build_skin(name, finder, prefix, map_names)
    nt, b, s = mat.node_tree, _principled(mat), L.SKIN
    radius, scale = L.subsurface(upm)
    _set(b, "Roughness", s["roughness"])
    _set(b, "IOR", s["ior"])
    _set(b, "Subsurface Weight", s["subsurface_weight"])
    _set(b, "Subsurface Radius", radius)
    _set(b, "Subsurface Scale", scale)
    _set(b, "Coat Weight", s["coat_weight"])
    _set(b, "Coat Roughness", s["coat_roughness"])
    _set(b, "Coat IOR", s["ior"])
    _set(b, "Sheen Weight", s["sheen_weight"])
    _set(b, "Sheen Roughness", s["sheen_roughness"])
    _set(b, "Specular IOR Level", s["specular"])
    if "RANDOM_WALK_SKIN" in {e.identifier for e in b.bl_rna.properties["subsurface_method"].enum_items}:
        b.subsurface_method = "RANDOM_WALK_SKIN"            # Cycles; EEVEE has one method
    cavity_img = finder.image(f"{prefix}_cavity", color=False)
    cav = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and cavity_img is not None and n.image == cavity_img),
               None)
    if cav is not None:
        for link in list(cav.outputs["Color"].links):        # the colour multiply build_skin made: lighter here
            if link.to_node.type == "MIX":
                link.to_node.inputs["Factor"].default_value = s["cavity_colour"]
        val = cav.outputs["Color"]
        if not b.inputs["Specular IOR Level"].is_linked:
            nt.links.new(_map_range(nt, val, 0.0, 1.0, 250, 650, s["specular"] * (1 - s["cavity_specular"]),
                                    s["specular"]), b.inputs["Specular IOR Level"])
        nt.links.new(_map_range(nt, val, 0.0, 1.0, 250, 450, s["roughness"] + s["cavity_roughness"],
                                s["roughness"]), b.inputs["Roughness"])
    return _mark(mat, "skin")


def build_teeth(name, finder) -> bpy.types.Material:
    t = L.TEETH
    mat = M.build_simple(name, finder, ("teeth_color",), ("teeth_normal",), base=(0.85, 0.8, 0.72, 1),
                         roughness=t["roughness"])
    b = _principled(mat)
    _set(b, "Subsurface Weight", t["subsurface_weight"])
    _set(b, "Coat Weight", t["coat_weight"])
    _set(b, "Coat Roughness", t["coat_roughness"])
    _set(b, "IOR", t["ior"])
    return _mark(mat, "teeth")


def build_eye(name, finder, part, upm) -> bpy.types.Material:
    """Base colour and normal from Eyes_Color / Eyes_Normal; the iris (a disc in the middle of the UVs) rougher
    than the sclera and sunk under the cornea with a bump; the cornea's wet surface as a clear coat over the eye,
    which ignores the bump and the normal map."""
    e = L.EYE
    mat = M.build_simple(name, finder, (f"{part}_color", "eyes_color"), (f"{part}_normal", "eyes_normal"),
                         base=(0.9, 0.9, 0.9, 1), roughness=e["sclera_roughness"])
    nt, b = mat.node_tree, _principled(mat)
    uv = nt.nodes.new("ShaderNodeTexCoord"); uv.location = (-1400, -700)
    off = nt.nodes.new("ShaderNodeVectorMath"); off.operation = "SUBTRACT"; off.location = (-1200, -700)
    off.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(uv.outputs["UV"], off.inputs[0])
    dist = nt.nodes.new("ShaderNodeVectorMath"); dist.operation = "LENGTH"; dist.location = (-1000, -700)
    nt.links.new(off.outputs["Vector"], dist.inputs[0])
    d = dist.outputs["Value"]
    r, w = e["iris_radius"], e["limbus_width"]
    mask = _map_range(nt, d, r - w / 2, r + w / 2, -800, -700, 1.0, 0.0, "SMOOTHSTEP")
    nt.links.new(_map_range(nt, mask, 0.0, 1.0, -400, -500, e["sclera_roughness"], e["iris_roughness"]),
                 b.inputs["Roughness"])
    bowl = _map_range(nt, d, 0.0, r, -800, -900, 1.0, 0.0)          # 1 - d / r, clamped
    sq = nt.nodes.new("ShaderNodeMath"); sq.operation = "MULTIPLY"; sq.location = (-600, -900)
    nt.links.new(bowl, sq.inputs[0]); nt.links.new(mask, sq.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump"); bump.location = (250, -600)
    bump.invert = True                                              # the iris is a bowl, not a dome
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = e["iris_depth_mm"] / 1000.0 * upm
    nt.links.new(sq.outputs["Value"], bump.inputs["Height"])
    nmap = next((n for n in nt.nodes if n.type == "NORMAL_MAP"), None)
    if nmap is not None:
        nt.links.new(nmap.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    _set(b, "Coat Weight", 1.0)
    _set(b, "Coat Roughness", e["cornea_roughness"])
    _set(b, "Coat IOR", e["cornea_ior"])
    return _mark(mat, "eye")


def _cutout(mat):
    """Alpha-tested see-through in EEVEE (Cycles reads the alpha as it is)."""
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "HASHED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True


def build_lashes(name, finder) -> bpy.types.Material:
    """A dark, slightly sheeny strand colour, cut out by the strand mask (Eyelashes_Color's alpha)."""
    s = L.LASHES
    mat = M._material(name)
    nd = M._Nodes(mat)
    _set(nd.bsdf, "Base Color", (*s["color"], 1.0))
    _set(nd.bsdf, "Roughness", s["roughness"])
    _set(nd.bsdf, "Sheen Weight", s["sheen_weight"])
    img = finder.image("eyelashes_color")       # only its alpha is used, but the simple material shows its colour
    if img is not None:
        t = nd.tex(img, -400, 0)
        nd.l.new(t.outputs["Alpha"], nd.bsdf.inputs["Alpha"])
    _cutout(mat)
    return _mark(mat, "lashes")


def build_wet(name) -> bpy.types.Material:
    w = L.WET
    mat = M.build_clear(name, alpha=w["alpha"], roughness=w["roughness"], ior=w["ior"])
    _cutout(mat)
    return _mark(mat, "wet")


def build_hidden(name) -> bpy.types.Material:
    mat = M.build_clear(name, alpha=0.0)
    _cutout(mat)
    return _mark(mat, "hidden")


def hair_colour_of(mat) -> tuple:
    """What a hair material says about its colour: ("MELANIN", melanin, redness), ("COLOR", rgb), or () when it
    doesn't tell (no material, or neither a hair nor a Principled BSDF on its surface)."""
    if mat is None or mat.node_tree is None:
        return ()
    nodes = mat.node_tree.nodes
    hair = next((n for n in nodes if n.type == "BSDF_HAIR_PRINCIPLED"), None)
    if hair is not None:
        if hair.parametrization == "MELANIN":
            return ("MELANIN", hair.inputs["Melanin"].default_value, hair.inputs["Melanin Redness"].default_value)
        if hair.parametrization == "COLOR":
            return ("COLOR", tuple(hair.inputs["Color"].default_value[:3]))
        rr = hair.inputs["Radial Roughness"].default_value
        return ("COLOR", L.absorption_colour(hair.inputs["Absorption Coefficient"].default_value, rr))
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
        return ("COLOR", tuple(bsdf.inputs["Base Color"].default_value[:3]))
    return ()


def build_hair(name, colour: tuple) -> bpy.types.Material:
    """Principled Hair BSDF (Chiang) for Cycles; for EEVEE, a Principled BSDF of about the same colour (a Material
    Output for each engine)."""
    h = L.HAIR
    mat = M._material(name)
    nd = M._Nodes(mat)
    n, l = nd.n, nd.l
    nd.out.target = "EEVEE"
    out_c = n.new("ShaderNodeOutputMaterial"); out_c.target = "CYCLES"; out_c.location = (900, 300)
    hair = n.new("ShaderNodeBsdfHairPrincipled"); hair.location = (550, 400)
    hair.model = "CHIANG"
    rr = h["radial_roughness"]
    if colour and colour[0] == "COLOR":
        hair.parametrization = "COLOR"
        hair.inputs["Color"].default_value = (*colour[1], 1.0)
        rgb = colour[1]
    else:
        mel, red = (colour[1], colour[2]) if colour else (h["melanin"], h["redness"])
        hair.parametrization = "MELANIN"
        hair.inputs["Melanin"].default_value = mel
        hair.inputs["Melanin Redness"].default_value = red
        rgb = L.hair_colour(mel, red, rr)
    for key, sock in (("roughness", "Roughness"), ("coat", "Coat"), ("ior", "IOR"),
                      ("random_color", "Random Color"), ("random_roughness", "Random Roughness")):
        _named(hair, sock, h[key])
    _named(hair, "Radial Roughness", rr)
    l.new(hair.outputs[0], out_c.inputs["Surface"])
    _set(nd.bsdf, "Base Color", (*rgb, 1.0))
    _set(nd.bsdf, "Roughness", h["roughness"] + 0.1)
    _set(nd.bsdf, "Sheen Weight", 0.3)
    _set(nd.bsdf, "Specular Tint", (*rgb, 1.0))       # the second, coloured highlight Unreal's hair shows
    return _mark(mat, "hair")


# --------------------------------------------------------------------------- swapping in and out


def _slot_record(obj, mat, root, cache):
    """Put `mat` in every material slot of obj, recording what each held (kept from an earlier swap when the look
    is on already). `cache`: what each data block's slots held, for objects that share their data."""
    rec = obj.get(PROP_SLOTS)
    if rec is not None:
        saved, added = dict(rec.get("saved", {})), int(rec.get("added", 0))
    else:
        key = obj.data.as_pointer()
        if key in cache:
            saved, added = cache[key]
        else:
            saved = {str(i): s.material for i, s in enumerate(obj.material_slots) if s.material is not None}
            added = 0
            cache[key] = (saved, added)
        if not obj.material_slots:
            obj.data.materials.append(None)
            added = 1
            cache[key] = (saved, added)
    put = {}
    for i, slot in enumerate(obj.material_slots):
        slot.material = mat
        put[str(i)] = mat
    obj[PROP_SLOTS] = {"root": root, "put": put, "saved": saved, "added": added}


def own_material(obj):
    """The object's active material, its own when Unreal Look shows a preview in its place."""
    mat, rec = obj.active_material, obj.get(PROP_SLOTS)
    if mat is None or rec is None or not mat.get(PROP_KIND):
        return mat
    return rec.get("saved", {}).get(str(obj.active_material_index))


def turn_on(root, scene) -> dict:
    """Swap the preview materials in for a character. Returns {"meshes", "hair", "textures"} counts."""
    finder = texture_finder(root)
    made: dict[str, bpy.types.Material] = {}
    cache: dict = {}
    meshes = part_meshes(root)
    for obj in meshes:
        part = L.part_of(obj.data.name)
        kind = L.KIND[part]
        key = "eye" + part if kind == "eye" else part
        if key not in made:
            name = f"{root.name}_{part}_{SUFFIX}"
            upm = units_per_metre(obj, scene)
            if kind == "skin":
                prefix = "head" if part == "head" else "body"
                maps = _map_names(obj) if part == "head" else []
                made[key] = build_skin(name, finder, prefix, maps, upm)
            elif kind == "eye":
                made[key] = build_eye(name, finder, part, upm)
            elif kind == "teeth":
                made[key] = build_teeth(name, finder)
            elif kind == "lashes":
                made[key] = build_lashes(name, finder)
            elif kind == "wet":
                made[key] = build_wet(name)
            else:
                made[key] = build_hidden(name)
        _slot_record(obj, made[key], root, cache)
    hair = hair_objects(root, scene)
    for obj in hair:
        rec = obj.get(PROP_SLOTS)
        own = rec["saved"].get("0") if rec is not None else (obj.material_slots[0].material
                                                             if obj.material_slots else None)
        colour = hair_colour_of(own)
        name = f"{own.name if own is not None else obj.name}_{SUFFIX}"
        mat = build_hair(name, colour)
        _slot_record(obj, mat, root, cache)
    root[PROP_ON] = True
    return {"meshes": len(meshes), "hair": len(hair), "textures": len(finder.files)}


def turn_off(root) -> dict:
    """Give the character's objects their own materials back. Returns {"objects", "kept": [object names]}."""
    done, kept = 0, []
    for obj in bpy.data.objects:
        rec = obj.get(PROP_SLOTS)
        if rec is None or rec.get("root") != root:
            continue
        current = [s.material for s in obj.material_slots]
        put = {int(k): v for k, v in rec.get("put", {}).items()}
        saved = {int(k): v for k, v in rec.get("saved", {}).items()}
        assign, remove, changed = L.restore_plan(current, put, saved, int(rec.get("added", 0)))
        for i, mat in assign.items():
            obj.material_slots[i].material = mat
        if remove:                          # all its slots (pop leaves the object's slot count as it was)
            obj.data.materials.clear()
        # a slot of data shared with an object given back before shows its own material already
        if any(current[i] != saved.get(i) for i in changed):
            kept.append(obj.name)
        del obj[PROP_SLOTS]
        done += 1
    if PROP_ON in root:
        del root[PROP_ON]
    purge()
    return {"objects": done, "kept": kept}


def purge() -> None:
    """Remove preview materials nothing uses any more."""
    for mat in list(bpy.data.materials):
        if mat.get(PROP_KIND) and mat.users == 0:
            bpy.data.materials.remove(mat)


# --------------------------------------------------------------------------- lights


def lights_preset(scene) -> str:
    state = scene.get(PROP_SCENE)
    return state.get("preset", SCENE_LIGHTS) if state is not None else SCENE_LIGHTS


def _sky_world(name, preset) -> bpy.types.World:
    zenith, horizon, ground, strength = L.LIGHTS[preset]["world"]
    world = bpy.data.worlds.new(name)
    if hasattr(world, "use_nodes") and not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new("ShaderNodeTexCoord"); coord.location = (-800, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); sep.location = (-600, 0)
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (-200, 0)
    rng = _map_range(nt, sep.outputs["Z"], -1.0, 1.0, -400, 0, 0.0, 1.0)
    nt.links.new(rng, ramp.inputs["Fac"])
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (*ground, 1.0)
    els[1].position, els[1].color = 1.0, (*zenith, 1.0)
    for pos, col in ((0.48, ground), (0.5, horizon)):
        e = els.new(pos)
        e.color = (*col, 1.0)
    bg = nt.nodes.new("ShaderNodeBackground"); bg.location = (100, 0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    out = nt.nodes.new("ShaderNodeOutputWorld"); out.location = (300, 0)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    world[PROP_KIND] = "world"
    return world


def _our_lights(state) -> list[bpy.types.Object]:
    """The lights a setup made. One an older version made didn't record them: the first of each of its names."""
    if state.get("lights") is not None:
        return [o for o in state["lights"].values() if o is not None]
    ours = []
    for p in L.light_placements(state["preset"], (0.0, 0.0, 0.0), 1.0):
        name = f"MFB Look {p['name']}"
        ours += sorted((o for o in state["collection"].objects if o.type == "LIGHT"
                        and (o.name == name or o.name.startswith(f"{name}."))), key=lambda o: o.name)[:1]
    return ours


def _remove_ours(scene, state) -> None:
    """Remove the setup's lights and their collection, and its world, unless another scene shows that world. What the
    user put in the collection moves to the scene's."""
    coll = state.get("collection")
    if coll is not None:
        for obj in _our_lights(state):
            data = obj.data
            bpy.data.objects.remove(obj)
            if data is not None and data.users == 0:
                bpy.data.lights.remove(data)
        objects, children = list(coll.objects), list(coll.children)
        bpy.data.collections.remove(coll)
        root = scene.collection
        for child in children:
            if child not in root.children_recursive:
                root.children.link(child)
        for obj in objects:
            if obj not in root.all_objects[:]:
                root.objects.link(obj)
    world = state.get("world_ours")
    if world is not None and world.get(PROP_KIND) == "world" and not any(
            s.world == world for s in bpy.data.scenes if s != scene):
        bpy.data.worlds.remove(world)


def _view_transform(scene) -> str | None:
    """Set Blender's view transform to the first of core.look.VIEW_TRANSFORMS this Blender has; returns it."""
    for name in L.VIEW_TRANSFORMS:
        try:
            scene.view_settings.view_transform = name
        except TypeError:
            continue
        return name
    return None


def set_lights(scene, preset: str, target, upm: float, film: bool = True) -> str | None:
    """Light the scene with a setup of core.look.LIGHTS aimed at `target`. Returns the view transform set (film), or
    None."""
    state = scene.get(PROP_SCENE)
    if state is None:
        vs = scene.view_settings
        state = {"view_transform": vs.view_transform, "look": vs.look, "exposure": vs.exposure, "gamma": vs.gamma}
        if scene.world is not None:
            state["world"] = scene.world
    else:                                               # another setup: replace it, keep what the first replaced
        state = {k: state[k] for k in state.keys()}
        scene.world = state.get("world")
        _remove_ours(scene, state)
    spec = L.LIGHTS[preset]
    coll = bpy.data.collections.new(LIGHTS_NAME)
    scene.collection.children.link(coll)
    lights = {}
    for p in L.light_placements(preset, tuple(target), upm):
        data = bpy.data.lights.new(f"MFB Look {p['name']}", p["kind"])
        data.energy, data.color = p["energy"], p["colour"]
        if p["kind"] == "AREA":
            data.size = p["size"]
        else:
            data.angle = p["size"]
        obj = bpy.data.objects.new(f"MFB Look {p['name']}", data)
        obj.location = p["location"]
        obj.rotation_euler = Vector(p["aim"]).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(obj)
        lights[str(len(lights))] = obj
    world = _sky_world(f"MFB Unreal Look {spec['label']}", preset)
    scene.world = world
    view = None
    if film:
        view = _view_transform(scene)
        scene.view_settings.look = "None"
        scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
    state.update(preset=preset, collection=coll, world_ours=world, lights=lights)
    scene[PROP_SCENE] = state
    return view


def clear_lights(scene) -> bool:
    """Give the scene its own world and view settings back and remove the setup's lights. False: none was set."""
    state = scene.get(PROP_SCENE)
    if state is None:
        return False
    state = {k: state[k] for k in state.keys()}
    ours = state.get("world_ours")
    scene.world = state.get("world")
    vs = scene.view_settings
    try:
        vs.view_transform = state.get("view_transform", vs.view_transform)
        vs.look = state.get("look", vs.look)
    except TypeError:                                   # a view the file's colour management doesn't have now
        pass
    vs.exposure, vs.gamma = state.get("exposure", 0.0), state.get("gamma", 1.0)
    if state.get("lights") is not None:
        state["lights"] = dict(state["lights"])         # the record goes before what it names
    del scene[PROP_SCENE]
    _remove_ours(scene, {**state, "world_ours": ours})
    return True


def show_in_views(context, scene_lights: bool) -> None:
    """Show the 3D views in Material Preview where they are in Solid or Wireframe; with scene_lights, make
    Material Preview use the scene's lights and world."""
    screen = getattr(context, "screen", None)
    for area in screen.areas if screen is not None else ():
        if area.type != "VIEW_3D":
            continue
        shading = area.spaces.active.shading
        if shading.type in {"SOLID", "WIREFRAME"}:
            shading.type = "MATERIAL"
        if scene_lights:
            shading.use_scene_lights = shading.use_scene_world = True


# --------------------------------------------------------------------------- operators and panel


def _root(name):
    root = bpy.data.collections.get(name)
    return root if root is not None and PROP_TEXTURES in root else None


class MFB_OT_unreal_look(bpy.types.Operator):
    """Show the character with materials close to Unreal's (on), or with its own materials (off)"""
    bl_idname = "mfb.unreal_look"
    bl_label = "Unreal Look"
    bl_options = {"REGISTER", "UNDO"}

    character: StringProperty(name="Character", description="The character's collection")
    enable: BoolProperty(name="On", default=True)

    @classmethod
    def description(cls, context, props):
        if props.enable:
            return ("Swap in materials close to Unreal's: scattering skin, wet eyes with depth, hair-like lashes and "
                    "hair. The character's own materials are kept and come back when you turn it off")
        return "Give the character its own materials back (quicker while you sculpt or animate)"

    def execute(self, context):
        root = _root(self.character)
        if root is None:
            self.report({"ERROR"}, f"{self.character or 'No character'} isn't a character the Character Assembler "
                                   f"built: assemble it first")
            return {"CANCELLED"}
        if self.enable:
            n = turn_on(root, context.scene)
            if not n["meshes"] and not n["hair"]:
                turn_off(root)
                self.report({"ERROR"}, f"{root.name} has no MetaHuman meshes or hair to show: assemble it with its "
                                       f"meshes")
                return {"CANCELLED"}
            show_in_views(context, scene_lights=lights_preset(context.scene) != SCENE_LIGHTS)
            msg = f"Unreal Look on for {root.name}: {n['meshes']} meshes"
            if n["hair"]:
                msg += f", {n['hair']} hair objects"
            if not n["textures"]:
                self.report({"WARNING"}, msg + "; no textures found in its textures folder, so flat colours: set "
                                               "Textures in the Character Assembler and assemble again")
            else:
                self.report({"INFO"}, msg)
        else:
            n = turn_off(root)
            msg = f"{root.name}'s own materials are back on {n['objects']} objects"
            if n["kept"]:
                self.report({"WARNING"}, msg + f"; kept the materials you changed since on {', '.join(n['kept'])}")
            else:
                self.report({"INFO"}, msg)
        return {"FINISHED"}


PRESET_ITEMS = ((SCENE_LIGHTS, "Scene", "The scene's own lights, world and colour settings"),
                *((k, v["label"], v["description"]) for k, v in L.LIGHTS.items()))


class MFB_OT_unreal_look_lights(bpy.types.Operator):
    """Light the scene with a setup for the Unreal Look, or give it its own lights back"""
    bl_idname = "mfb.unreal_look_lights"
    bl_label = "Light Setup"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(name="Setup", items=PRESET_ITEMS, default="STUDIO")
    character: StringProperty(name="Character", description="The character the lights aim at")
    film: BoolProperty(name="Unreal Colours", default=True,
                       description="Show the scene through Blender's ACES view transform: Unreal's default "
                                   "tonemapper matches ACES")

    def execute(self, context):
        scene = context.scene
        if self.preset == SCENE_LIGHTS:
            if clear_lights(scene):
                self.report({"INFO"}, "The scene's own lights, world and colours are back")
            return {"FINISHED"}
        root = _root(self.character) or next(iter(characters(scene)), None)
        if root is None:
            self.report({"ERROR"}, "No assembled character in this scene to light: assemble one first")
            return {"CANCELLED"}
        meshes = part_meshes(root)
        upm = units_per_metre(meshes[0], scene) if meshes else 1.0
        view = set_lights(scene, self.preset, head_target(root, scene), upm, self.film)
        show_in_views(context, scene_lights=True)
        label = L.LIGHTS[self.preset]["label"]
        if self.film and view is None:
            self.report({"WARNING"}, f"{label} lights on {root.name}; this Blender has no ACES, AgX or Filmic view, "
                                     f"so the colours stay as they were")
        else:
            self.report({"INFO"}, f"{label} lights on {root.name}" + (f", seen through {view}" if view else ""))
        return {"FINISHED"}


class MFB_PT_unreal_look(bpy.types.Panel):
    bl_label = "Unreal Look"
    bl_idname = "MFB_PT_unreal_look"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        roots = characters(context.scene)
        if not roots:
            layout.label(text="Assemble a character first", icon="INFO")
            return
        for root in roots:
            row = layout.row(align=True)
            row.label(text=root.name, icon="OUTLINER_COLLECTION")
            on = is_on(root)
            for value, label in ((False, "Simple"), (True, "Unreal")):
                op = row.operator(MFB_OT_unreal_look.bl_idname, text=label, depress=on == value)
                op.character, op.enable = root.name, value
        layout.label(text="Light Setup:")
        row = layout.row(align=True)
        current = lights_preset(context.scene)
        for value, label, _ in PRESET_ITEMS:
            op = row.operator(MFB_OT_unreal_look_lights.bl_idname, text=label, depress=current == value)
            op.preset, op.character = value, roots[0].name
        shading = getattr(context.space_data, "shading", None)
        if shading is not None and shading.type in {"SOLID", "WIREFRAME"} and any(is_on(r) for r in roots):
            layout.label(text="Use Material Preview or Rendered to see it", icon="SHADING_TEXTURE")


CLASSES = (MFB_OT_unreal_look, MFB_OT_unreal_look_lights, MFB_PT_unreal_look)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

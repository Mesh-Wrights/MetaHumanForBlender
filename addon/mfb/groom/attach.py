"""Attach Hair: hair Curves objects follow a character's head or body skin as the face rig and the body move.

Attach sets each hair's surface to the character's LOD 0 head (or body) mesh with its UV map, stores where each
strand's root sits on that mesh at rest (`surface_uv_coordinate`), turns on the mesh's Rest Position attribute and
adds a geometry nodes modifier with Blender's Deform Curves on Surface node, first in the hair's modifier stack.
That node finds each root's triangle by its UV and moves the strand from where the triangle is at rest (the mesh's
`rest_position` attribute: its vertices before shape keys and modifiers) to where it is now, so both the face rig's
blend shapes and the joints (the Armature modifier) count. The hair is parented to the mesh, so it moves with the
character's object too. The modifier's node group can show a share of the strands in the viewport, for speed
(one setting for all attached hair in the file, kept in the group); renders and exports keep them all.

Detach puts back what Attach changed. Export Groom turns surface deform modifiers off while it reads the hair
(`at_rest`), so the groom is written at rest, as Unreal binds it.

Every selected hair is checked and measured before any is changed, so a refusal leaves them all as they were.
"""
from __future__ import annotations

from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from ..blender import meshio as MIO
from ..blender.bind import character_mesh
from ..blender.build import FOLLOW
from ..blender.rig import PROP_METRES
from ..core import hair_attach as H

DEFORM_NODE = "GeometryNodeDeformCurvesOnSurface"
GROUP_NAME = MOD_NAME = "MfB Attach Hair"
PROP_GROUP = "mfb_attach_hair"          # on the node group: its version
GROUP_VERSION = 1
SHARE_NODE = "Viewport Strands"         # the group's Random Value node: its Probability is the share shown
# On an attached hair object: {"rig", "skin": HEAD/BODY, "surface": mesh name, "parent", "parent_type",
# "parent_bone", "prev_surface", "prev_uv_map", "muted": [{"name", "viewport", "render"}] the modifiers it turned off}.
# "parent" and "prev_surface" are names, as in files saved before; "parent_ob" and "prev_surface_ob" point to the
# objects, which can be renamed.
PROP_ATTACH = "mfb_hair_attach"
PROP_REST_BY = "mfb_rest_by_attach"     # on a skin mesh: need_rest turned its Rest Position on
UV_ATTR = "surface_uv_coordinate"
SAVED_UV = ".mfb_uv_before_attach"      # the strands' UVs on the surface they had before Attach


class Refused(Exception):
    """Why the hair can't be attached; nothing is changed."""


def unsupported() -> str:
    """Why this Blender can't attach hair, or "" when it can."""
    if not hasattr(bpy.types, DEFORM_NODE) or "add_rest_position_attribute" not in bpy.types.Object.bl_rna.properties:
        return "Attach Hair needs Blender's Deform Curves on Surface node and Rest Position (Blender 3.5 or later)"
    return ""


# --------------------------------------------------------------------------- modifiers


def deforms_on_surface(mod) -> bool:
    """A geometry nodes modifier whose node tree holds Deform Curves on Surface: Attach Hair's own, or the "Surface
    Deform" Blender adds when a surface is set with Curves > Snap / Surface. Node groups inside it aren't searched:
    they may do more than deform."""
    tree = getattr(mod, "node_group", None) if mod.type == "NODES" else None
    return tree is not None and any(n.bl_idname == DEFORM_NODE for n in tree.nodes)


def _moves_with_surface(mod) -> bool:
    """deforms_on_surface, or a node group inside the modifier's does it: hair set up by hand."""
    def holds(tree, seen):
        if tree is None or tree in seen:
            return False
        seen.add(tree)
        return any(n.bl_idname == DEFORM_NODE or holds(getattr(n, "node_tree", None), seen) for n in tree.nodes)
    return mod.type == "NODES" and holds(mod.node_group, set())


def own_modifier(obj):
    """Attach Hair's modifier on `obj`, or None."""
    return next((m for m in obj.modifiers if m.type == "NODES" and m.node_group is not None
                 and PROP_GROUP in m.node_group), None)


def is_attached(obj) -> bool:
    return obj is not None and obj.type == "CURVES" and PROP_ATTACH in obj


def node_group(create: bool = True):
    """The node group of Attach Hair's modifiers: Deform Curves on Surface, then (in the viewport only) a random
    share of the strands kept. None when there is none yet and `create` is False."""
    tree = next((g for g in bpy.data.node_groups if g.get(PROP_GROUP) == GROUP_VERSION and g.library is None
                 and g.nodes.get(SHARE_NODE) is not None), None)
    if tree is not None or not create:
        return tree
    tree = bpy.data.node_groups.new(GROUP_NAME, "GeometryNodeTree")
    tree[PROP_GROUP] = GROUP_VERSION
    face = tree.interface
    face.new_socket("Curves", in_out="INPUT", socket_type="NodeSocketGeometry")
    face.new_socket("Curves", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    gin, gout = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    deform = nodes.new(DEFORM_NODE)
    viewport = nodes.new("GeometryNodeIsViewport")
    rand = nodes.new("FunctionNodeRandomValue")
    rand.name = rand.label = SHARE_NODE
    rand.data_type = "BOOLEAN"
    share_socket(tree).default_value = 1.0
    hide = nodes.new("FunctionNodeBooleanMath")
    hide.operation = "NIMPLY"                    # in the viewport and not kept
    delete = nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "CURVE"
    for i, n in enumerate((gin, deform, viewport, rand, hide, delete, gout)):
        n.location = (200.0 * i, 0.0)
    links.new(gin.outputs[0], deform.inputs[0])
    links.new(viewport.outputs[0], hide.inputs[0])
    links.new(next(s for s in rand.outputs if s.type == "BOOLEAN"), hide.inputs[1])
    links.new(deform.outputs[0], delete.inputs[0])
    links.new(hide.outputs[0], delete.inputs[1])
    links.new(delete.outputs[0], gout.inputs[0])
    return tree


def share_socket(tree):
    """The input that holds the share of strands shown in the viewport (0 to 1), in Attach Hair's node group."""
    return next(s for s in tree.nodes[SHARE_NODE].inputs if s.name == "Probability")


def shares(objects) -> list:
    """The share_socket of each node group that moves these hair objects with the skin."""
    trees = {m.node_group for o in objects for m in getattr(o, "modifiers", ())
             if m.type == "NODES" and m.node_group is not None and PROP_GROUP in m.node_group}
    return [share_socket(t) for t in trees if t.nodes.get(SHARE_NODE) is not None]


def _move_first(obj, mod) -> None:
    index = list(obj.modifiers).index(mod)
    if index == 0:
        return
    if hasattr(obj.modifiers, "move"):
        obj.modifiers.move(index, 0)
    else:                                        # Blender before 4.2 has no modifiers.move
        from ..blender.ctx import window_override
        with bpy.context.temp_override(**window_override(), object=obj, active_object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)


@contextmanager
def at_rest(objects):
    """While inside, the surface deform modifiers of `objects` are off in the viewport, so the hair reads as it was
    made: at rest, whatever the face and body do."""
    held = []
    for obj in objects:
        for mod in getattr(obj, "modifiers", ()):
            if mod.show_viewport and deforms_on_surface(mod):
                mod.show_viewport = False
                held.append((obj.name, mod.name))
    try:
        yield len(held)
    finally:
        for obj_name, mod_name in held:
            obj = bpy.data.objects.get(obj_name)
            mod = obj.modifiers.get(mod_name) if obj is not None else None
            if mod is not None:
                mod.show_viewport = True


# --------------------------------------------------------------------------- the character


def _partners(arm) -> list:
    """`arm` and the other skeleton of its character when it was assembled with split skeletons (build.follow_bones
    pairs them with FOLLOW constraints)."""
    found = [arm]
    for pb in arm.pose.bones:
        for con in pb.constraints:
            if con.name.startswith(FOLLOW) and getattr(con, "target", None) is not None and con.target not in found:
                found.append(con.target)
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and obj not in found and any(
                con.name.startswith(FOLLOW) and getattr(con, "target", None) == arm
                for pb in obj.pose.bones for con in pb.constraints):
            found.append(obj)
    return found


def skins(arm) -> dict:
    """{"HEAD": the character's head skin mesh, "BODY": its body skin mesh}, the lowest LOD built of each (LOD 0
    when there is one), or None."""
    out = {H.HEAD: None, H.BODY: None}
    for a in _partners(arm):
        for key, role in ((H.HEAD, "head"), (H.BODY, "body")):
            out[key] = out[key] or character_mesh(a, role)
    return out


def _is_character(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and any(skins(obj).values())


def _character_of(obj):
    if obj.type == "ARMATURE":
        return obj if _is_character(obj) else None
    return obj.parent if obj.parent is not None and _is_character(obj.parent) else None


def pick_character(context, name: str = ""):
    """The character to attach to: the armature named `name`; else the one selected (its rig or one of its meshes);
    else the scene's only one. Raises Refused."""
    if name:
        arm = context.scene.objects.get(name)
        if not _is_character(arm):
            raise Refused(f"{name} is not the rig of an assembled character in this scene")
        return arm
    picked = {}
    for obj in context.selected_objects:
        arm = _character_of(obj) if obj.type != "CURVES" else None
        if arm is not None:
            picked.setdefault(min(a.name for a in _partners(arm)), arm)
    if len(picked) > 1:
        raise Refused(f"Select one character, not {len(picked)}")
    if picked:
        return next(iter(picked.values()))
    rigs = {}
    for obj in context.scene.objects:
        if _is_character(obj):
            rigs.setdefault(min(a.name for a in _partners(obj)), obj)
    if len(rigs) == 1:
        return next(iter(rigs.values()))
    raise Refused("Select the character (its rig or one of its meshes) with the hair" if rigs
                  else "No assembled character in this scene: assemble one with the Character Assembler first")


# --------------------------------------------------------------------------- measuring


def uv_map_of(mesh_obj) -> str:
    """The UV map the hair finds its place by: the Character Assembler's "UVMap", else the one used for rendering."""
    layers = mesh_obj.data.uv_layers
    if layers.get("UVMap") is not None:
        return "UVMap"
    layer = layers.active_render or layers.active
    return layer.name if layer is not None else ""


class _Skin:
    """A skin mesh at rest (its vertices before shape keys and modifiers, as `rest_position` holds them), in its own
    space, with a tree to find the nearest point on it. Positions are looked up around the middle of the mesh, as
    bind.Surface does, for float32 precision."""

    def __init__(self, mesh_obj, uv_name: str):
        me = mesh_obj.data
        me.calc_loop_triangles()
        self.obj = mesh_obj
        self.points = MIO.positions(me, np.float64)
        self.tris = MIO.triangles(me)
        loops = MIO.read(me.loop_triangles, "loops", 3, np.int64)
        self.corner_uvs = MIO.read(me.uv_layers[uv_name].data, "uv", 2, np.float64)[loops]
        self.size = H.size_of(self.points)
        self.middle = (self.points.min(axis=0) + self.points.max(axis=0)) / 2.0 if len(self.points) else np.zeros(3)
        self.tree = BVHTree.FromPolygons((self.points - self.middle).tolist(), self.tris.tolist(), all_triangles=True)

    def nearest(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(nearest points, their triangles, distances) of `local` points (in the mesh's space)."""
        loc = np.empty((len(local), 3), np.float64)
        tri = np.empty(len(local), np.int64)
        dist = np.empty(len(local), np.float64)
        find = self.tree.find_nearest
        for i, p in enumerate((local - self.middle).tolist()):
            hit, _n, index, d = find(p)
            loc[i], tri[i], dist[i] = hit, index, d
        return loc + self.middle, tri, dist

    def uvs(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the UV of the nearest point on the skin to each of `local`, the distance to it)."""
        if not len(local):
            return np.zeros((0, 2)), np.zeros(0)
        loc, tri, dist = self.nearest(local)
        return H.root_uvs(loc, self.points[self.tris[tri]], self.corner_uvs[tri]), dist


def hair_roots(hair) -> np.ndarray:
    """(N, 3) the root of each strand of the hair Curves object, as made (no modifiers), in world space."""
    data = hair.data
    if not len(data.curves):
        return np.zeros((0, 3))
    offsets = MIO.read(data.curve_offset_data, "value", 1, np.int64)
    points = MIO.read(data.position_data, "vector", 3, np.float64)
    return H.transform(hair.matrix_world, points[H.root_indices(np.diff(offsets))])


def _refusal(hair) -> str:
    if hair.library or hair.data.library:
        return f"{hair.name} is linked from another file"
    if hair.mode != "OBJECT":
        return f"{hair.name} is being edited: switch to Object Mode"
    return ""


def _unit_mm(arm) -> float:
    """Millimetres per scene unit for the character (assembled at 1 unit = 1 m, or 1 cm)."""
    return 1000.0 if arm.get(PROP_METRES, True) else 10.0


# --------------------------------------------------------------------------- attach and detach


def keep_world(obj, parent, parent_type: str = "OBJECT", parent_bone: str = "") -> None:
    world = obj.matrix_world.copy()
    obj.parent = parent
    if parent is not None:
        obj.parent_type = parent_type
        if parent_type == "BONE":
            obj.parent_bone = parent_bone
    obj.matrix_parent_inverse = Matrix()
    obj.matrix_world = world


def _hold(state: dict, key: str, obj) -> None:
    """Keep an object in an attached hair's record (PROP_ATTACH): the object, and its name."""
    state.pop(f"{key}_ob", None)
    state[key] = obj.name if obj is not None else ""
    if obj is not None:
        state[f"{key}_ob"] = obj


def _held(state: dict, key: str):
    """The object `_hold` kept, whatever its name is now, or None when there was none or it is gone. An object that
    was deleted can live on in the file, as the record points to it: it is gone when no scene has it."""
    obj = state.get(f"{key}_ob") or bpy.data.objects.get(state.get(key) or "")
    return obj if obj is not None and obj.users_scene else None


def _record(hair) -> dict:
    """The hair's record, without pointers to objects that were removed from the file."""
    return {k: v for k, v in hair[PROP_ATTACH].to_dict().items() if v is not None}


def need_rest(surface) -> None:
    """Turn Rest Position on on a skin mesh hair moves with, remembering that this did it."""
    if not surface.add_rest_position_attribute:
        surface.add_rest_position_attribute = True
        surface[PROP_REST_BY] = True


def release_rest(surface) -> None:
    """Turn Rest Position off again on `surface` when need_rest turned it on and no hair moves with it now: attached
    hair, the eyelashes, or hair with Blender's own surface deform, set up by hand."""
    if surface is not None and surface.get(PROP_REST_BY) and not any(
            o.type == "CURVES" and o.data.surface == surface and any(map(_moves_with_surface, o.modifiers))
            for o in bpy.data.objects):
        surface.add_rest_position_attribute = False
        del surface[PROP_REST_BY]


def attach(context, arm, hairs: list, skin: str = "AUTO") -> tuple[dict, list[str]]:
    """Attach the hair Curves objects `hairs` to the character of `arm`: each to its head (HEAD), its body (BODY), or
    (AUTO) the one most of its roots are nearest at rest. Returns ({hair name: "HEAD"/"BODY"}, notes). Raises Refused
    before changing anything."""
    why = unsupported()
    if why:
        raise Refused(why)
    if not hairs:
        raise Refused("Select the hair Curves objects to attach, and the character")
    for hair in hairs:
        why = _refusal(hair)
        if why:
            raise Refused(why)
    meshes = skins(arm)
    if skin != "AUTO" and meshes[skin] is None:
        part = "head" if skin == H.HEAD else "body"
        raise Refused(f"{arm.name} has no {part} mesh ({part}_lod<n>_mesh) to attach the hair to")
    surfaces = {}
    for key, mesh_obj in meshes.items():
        if mesh_obj is None or (skin != "AUTO" and key != skin):
            continue
        uv_name = uv_map_of(mesh_obj)
        if not uv_name:
            raise Refused(f"{mesh_obj.name} has no UV map: hair finds its place on the skin by its UVs")
        surfaces[key] = _Skin(mesh_obj, uv_name)

    # measure every hair before changing any
    plans, notes = [], []
    for hair in hairs:
        roots = hair_roots(hair)
        found = {}
        for key, surf in surfaces.items():
            local = H.transform(np.linalg.inv(np.array(surf.obj.matrix_world, np.float64)), roots)
            found[key] = surf.uvs(local)
        if skin != "AUTO":
            key = skin
        else:
            key = H.pick_surface(found[H.HEAD][1] if H.HEAD in found else None,
                                 found[H.BODY][1] if H.BODY in found else None)
        uvs, dist = found[key]
        surf = surfaces[key]
        far, median = H.off_skin(dist, surf.size)
        if far > 0.5:
            mm = _unit_mm(arm)
            notes.append(f"{hair.name}: most roots are off the {key.lower()} at rest (median "
                         f"{median * mm:.1f} mm away). Strands keep that gap; if the hair was groomed on a posed "
                         "face or body, put the character at rest and groom it there")
        plans.append((hair, key, surf, uvs))

    tree = node_group()
    context.view_layer.update()                      # parents' matrices, for keeping the hair where it is
    done = {}
    for hair, key, surf, uvs in plans:
        mesh_obj = surf.obj
        if PROP_ATTACH in hair:
            state = _record(hair)
        else:
            state = {"parent_type": hair.parent_type, "parent_bone": hair.parent_bone,
                     "prev_uv_map": hair.data.surface_uv_map, "muted": []}
            _hold(state, "parent", hair.parent)
            _hold(state, "prev_surface", hair.data.surface)
        curves = hair.data
        attr = curves.attributes.get(UV_ATTR)
        if attr is not None and (attr.domain != "CURVE" or attr.data_type != "FLOAT2"):
            curves.attributes.remove(attr)
            attr = None
        if (PROP_ATTACH not in hair and attr is not None and state["prev_surface"]
                and state["prev_surface"] != mesh_obj.name and curves.attributes.get(SAVED_UV) is None):
            saved = curves.attributes.new(SAVED_UV, "FLOAT2", "CURVE")
            MIO.write(saved.data, "vector", MIO.read(attr.data, "vector", 2, np.float32))
        if attr is None:
            attr = curves.attributes.new(UV_ATTR, "FLOAT2", "CURVE")
        if len(uvs):
            MIO.write(attr.data, "vector", uvs)
        before = curves.surface if PROP_ATTACH in hair else None
        curves.surface = mesh_obj
        curves.surface_uv_map = surf_uv = uv_map_of(mesh_obj)
        need_rest(mesh_obj)
        keep_world(hair, mesh_obj)
        muted = {m["name"] for m in state["muted"]}
        for mod in hair.modifiers:                   # one deformer only: Blender's own would move the hair twice
            if deforms_on_surface(mod) and mod != own_modifier(hair) and mod.name not in muted:
                state["muted"].append({"name": mod.name, "viewport": int(mod.show_viewport),
                                       "render": int(mod.show_render)})
                mod.show_viewport = mod.show_render = False
        mod = own_modifier(hair)
        if mod is None:
            mod = hair.modifiers.new(MOD_NAME, "NODES")
        mod.node_group = tree
        _move_first(hair, mod)
        state.update({"rig": arm.name, "skin": key, "surface": mesh_obj.name, "uv_map": surf_uv})
        hair[PROP_ATTACH] = state
        if before != mesh_obj:
            release_rest(before)
        hair.update_tag()
        done[hair.name] = key
    return done, notes


def moved(hair, src_mesh, src_arm, dst_mesh, dst_arm) -> None:
    """The hair went from one character's skin to another's (Refit Groom): the skin it moves with now holds its rest
    position, and Detach gives back the new character's parent and surface."""
    if any(deforms_on_surface(m) for m in hair.modifiers):
        need_rest(dst_mesh)
    if is_attached(hair):
        state = _record(hair)
        for key in ("prev_surface", "parent"):
            was = _held(state, key)
            if was in (src_mesh, src_arm):
                _hold(state, key, dst_mesh if was == src_mesh else dst_arm)
        state["rig"], state["surface"] = dst_arm.name, dst_mesh.name
        hair[PROP_ATTACH] = state
    release_rest(src_mesh)


def detach(hairs: list, notes: list | None = None) -> int:
    """Take Attach Hair off `hairs`, putting back their parent, surface, UVs and modifiers. Returns how many were
    attached; `notes` gets what couldn't be put back."""
    count = 0
    for hair in hairs:
        if not is_attached(hair):
            continue
        state = _record(hair)
        mod = own_modifier(hair)
        if mod is not None:
            hair.modifiers.remove(mod)
        for held in state.get("muted", []):
            m = hair.modifiers.get(held["name"])
            if m is not None:
                m.show_viewport, m.show_render = bool(held["viewport"]), bool(held["render"])
        curves = hair.data
        saved = curves.attributes.get(SAVED_UV)
        if saved is not None:
            attr = curves.attributes.get(UV_ATTR) or curves.attributes.new(UV_ATTR, "FLOAT2", "CURVE")
            MIO.write(attr.data, "vector", MIO.read(saved.data, "vector", 2, np.float32))
            curves.attributes.remove(curves.attributes[SAVED_UV])
        surface = curves.surface
        parent, before = _held(state, "parent"), _held(state, "prev_surface")
        curves.surface = before
        curves.surface_uv_map = state.get("prev_uv_map", "")
        keep_world(hair, parent, state.get("parent_type", "OBJECT"), state.get("parent_bone", ""))
        gone = [f"{what} {state[key]}" for what, key, obj in (("parent", "parent", parent),
                                                              ("surface", "prev_surface", before))
                if state.get(key) and obj is None]
        if gone and notes is not None:
            notes.append(f"{hair.name}'s {' and '.join(gone)} from before Attach Hair "
                         f"{'is' if len(gone) == 1 else 'are'} gone, so it has none now")
        del hair[PROP_ATTACH]
        release_rest(surface)
        hair.update_tag()
        count += 1
    return count


def selected_hair(context) -> list:
    return [o for o in context.selected_objects if o.type == "CURVES"]

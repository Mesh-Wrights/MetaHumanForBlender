"""Refit to Character (Character Assembler > Bind to Body): fit garments made on one character's body onto another's.

Each selected garment is read at rest, its mesh and each of its shape keys (not the pose, not its modifiers), in the
space of the rig it was made on (From). A copy of it is made, moved onto the other character (To) by core.refit:
every vertex goes from its nearest point on From's skin to the same point on To's, at the same distance from it,
then the moves are smoothed where the cloth is loose, and rigid parts are kept whole. The skins are the characters'
LOD 0 body meshes (their Basis), and their LOD 0 heads when both have one with the same faces, each in its own rig's
space (a split head rig shares its body's), in real units: a rig assembled in metres or in centimetres. Where the
characters stand and how they are posed doesn't matter, and a body reshaped in Blender counts as it is.

The two bodies must have the same faces on the same vertices. The triangles are cut on From's and used by vertex
number on To's, since Blender can cut a quad of each along another diagonal.

The copies are bound to To's rig: with the weights of the skin the fit used, placed by To's rig as it stands, as Bind
to Body gives them (bind.bind_meshes), or with Keep Weights, the garments' own, for which To's rig must deform with
the same joints as From's. A piece bound with Bind to Garment and refit with its garment follows the garment's copy:
bound to it again, or with Keep Weights, keeping its own weights. A ring fitted with Ring Fit is weighted to one joint
and never bends: its copy keeps its shape and is fitted on the same finger of To, as Fit Ring does, with the options it
was fitted with and a record of its own (`_ring_plan`). Nails made with Make Nails are left out: they are made for
each body. A copy's modifiers and drivers that read From's rig,
body or head read To's, and its modifiers' distances are in To's units (`_Carried`); the settings a modifier holds (a
Cloth's collisions) are read too, and a collection there that holds one of From's objects is refused. The garments themselves don't change. Everything is checked and worked out before anything is
made, and what was made is taken back if anything fails, so a refusal makes nothing.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import meshio as MIO
from ..core import bind as B
from ..core import refit as R
from ..dna.reader import read_dna
from . import bind, garment, nail_maker, penetration, rig, rings
from .build import PROP_DNA_PATH, PROP_MESH_INDEX, same_corners
from .fit_report import not_shown

LOOSE_MM = 20.0         # from this far from the skin, a garment's moves are smoothed fully
SMOOTH_MM = 50.0        # ... over about this far along it
FAR_MM = 100.0          # a garment further than this from From's skin, as a median, gets a note: is it From's?
PREVIEW_MARKS = (rig.PROP_PREVIEW_HIDDEN, "mfb_game_lod_shown")     # what the game LOD preview puts on what it shows


class Refused(Exception):
    """Why the garments can't be refit; nothing is made."""


def _some(names, most: int = 3) -> str:
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# ---------------------------------------------------------------- the characters

def units_per_metre(arm) -> float:
    """Blender units per metre in a character's rig space: 1 assembled in metres, 100 in centimetres. Read from the
    DNA's skeleton only for a rig that doesn't record it (rig.assembled_in_metres)."""
    recorded = rig.PROP_METRES in arm and (arm[rig.PROP_METRES] or arm.get(rig.PROP_UNITS, 1) >= rig.UNITS_VERSION)
    dna = None
    if not recorded:
        path = arm.get(rig.PROP_BODY_DNA) or arm.get(PROP_DNA_PATH)
        try:
            dna = read_dna(path, geometry=False, blend_shapes=False) if path else None
        except Exception:
            dna = None
    return 1.0 if rig.assembled_in_metres(arm, dna) else 100.0


def _rig_matrix(obj, arm) -> np.ndarray:
    """(4, 4) the transform of `obj` in the space of the armature `arm`: from its parenting when it is the armature's
    child (that holds even where the view layer doesn't keep its placement up to date), else from both placements."""
    if obj.parent == arm and obj.parent_type == "OBJECT":
        return np.array(obj.matrix_parent_inverse @ obj.matrix_basis, np.float64)
    return np.array(arm.matrix_world.inverted() @ obj.matrix_world, np.float64)


def _apply(m: np.ndarray, co: np.ndarray) -> np.ndarray:
    return co @ m[:3, :3].T + m[:3, 3]


def _same_faces(a, b) -> bool:
    """Whether two meshes have the same faces on the same vertex numbers."""
    if (len(a.vertices), len(a.polygons), len(a.loops)) != (len(b.vertices), len(b.polygons), len(b.loops)):
        return False
    return (np.array_equal(MIO.read(a.polygons, "loop_total", dtype=np.int64),
                           MIO.read(b.polygons, "loop_total", dtype=np.int64))
            and np.array_equal(MIO.read(a.loops, "vertex_index", dtype=np.int64),
                               MIO.read(b.loops, "vertex_index", dtype=np.int64)))


def _off_dna(obj) -> bool:
    """Whether a character mesh no longer has its DNA mesh's faces on the same vertices (False when the DNA can't be
    read)."""
    try:
        mi = int(obj[PROP_MESH_INDEX])
        src = read_dna(obj[PROP_DNA_PATH], blend_shapes=False, meshes={mi}).meshes[mi]
    except Exception:
        return False
    return src is not None and not same_corners(obj.data, src)


class _Skin:
    """A character's LOD 0 skin at rest: its body, and its head if it has one (penetration.skin_meshes), each read by
    its Basis in its rig's space, in the rig's units."""

    def __init__(self, context, arm):
        try:
            meshes = penetration.skin_meshes(context, arm)
        except penetration.Refused as e:
            raise Refused(str(e)) from None
        self.arm, self.body = arm, meshes[0]
        self.head = meshes[1] if len(meshes) > 1 else None
        self.per_metre = units_per_metre(arm)

    @staticmethod
    def rest(obj) -> np.ndarray:
        """(V, 3) a skin mesh's Basis in its armature's space (a split head rig's space is its body rig's: the
        character's DNAs share one frame)."""
        return _apply(_rig_matrix(obj, obj.parent), MIO.basis_positions(obj.data, np.float64))


def _differ(a, b, role: str) -> str:
    """Why two skin meshes of `role` can't be matched vertex by vertex."""
    off = [o for o in (a, b) if _off_dna(o)]
    if off:
        return (f"{_some(f'{o.name} ({o.parent.name})' for o in off)} no longer "
                f"{'has its DNA mesh' + chr(39) + 's' if len(off) == 1 else 'have their DNA meshes' + chr(39)} faces "
                "on the same vertices: its topology or its vertex order was changed. Assemble that character again")
    return (f"The LOD 0 {role} meshes {a.name} ({a.parent.name}, {len(a.data.vertices)} vertices) and {b.name} "
            f"({b.parent.name}, {len(b.data.vertices)} vertices) don't have the same faces on the same vertices: a "
            f"garment can be refit only between two {'bodies' if role == 'body' else 'heads'} of the same topology")


class Pair:
    """From's skin and To's, joined vertex by vertex: the points of each at rest in its rig's space, the triangles cut
    on From's, and a tree of them to find the nearest. The trees hold float32 positions: they are made around the
    middle of the skin. Raises Refused when the bodies don't have the same faces on the same vertices."""

    def __init__(self, src: _Skin, dst: _Skin):
        if not _same_faces(src.body.data, dst.body.data):
            raise Refused(_differ(src.body, dst.body, "body"))
        meshes, self.notes = [(src.body, dst.body)], []
        if src.head is not None and dst.head is not None:
            if _same_faces(src.head.data, dst.head.data):
                meshes.append((src.head, dst.head))
            else:
                self.notes.append(f"The LOD 0 heads of {src.arm.name} and {dst.arm.name} don't have the same faces: "
                                  "only the bodies were used")
        elif src.head is not None or dst.head is not None:
            bare = dst.arm if src.head is not None else src.arm
            self.notes.append(f"{bare.name} has no LOD 0 head: only the bodies were used")
        self.heads = len(meshes) > 1
        points_a, points_b, tris, base = [], [], [], 0
        for a, b in meshes:
            points_a.append(_Skin.rest(a))
            points_b.append(_Skin.rest(b))
            a.data.calc_loop_triangles()
            tris.append(MIO.triangles(a.data) + base)
            base += len(a.data.vertices)
        self.src, self.dst, self.tris = np.concatenate(points_a), np.concatenate(points_b), np.concatenate(tris)
        if not len(self.tris):
            raise Refused(f"{src.body.name} has no faces")
        self.scale = dst.per_metre / src.per_metre          # To's units per From's
        self.mm = 1000.0 / src.per_metre                     # mm per unit of From's
        self.middle = (self.src.min(axis=0) + self.src.max(axis=0)) / 2.0
        self.tree = BVHTree.FromPolygons((self.src - self.middle).tolist(), self.tris.tolist(), all_triangles=True)

    def nearest(self, points: np.ndarray) -> np.ndarray:
        """(N,) the triangle of From's skin nearest to each point (in From's rig space)."""
        out = np.empty(len(points), np.int64)
        find = self.tree.find_nearest
        for i, p in enumerate((points - self.middle).tolist()):
            out[i] = find(p)[2]
        return out


# ---------------------------------------------------------------- the garments

def bound_rig(obj, rigs):
    """The rig `obj` is bound to: the object of its active Armature modifier, else its parent when that is one of the
    characters' `rigs`; None for neither."""
    active = bind._active_armatures(obj)
    if active:
        return active[0].object
    return obj.parent if obj.parent in rigs else None


def source_rig(rigs, garments):
    """The character's rig the garments are bound to, if they share one."""
    owners = {bound_rig(o, rigs) for o in garments} - {None}
    owner = next(iter(owners)) if len(owners) == 1 else None
    return owner if owner in rigs else None


def _joint_groups(obj, names) -> set[str]:
    """The vertex groups of `obj` named after one of `names` that weigh some vertex."""
    index = {g.index: g.name for g in obj.vertex_groups if g.name in names}
    return {index[g.group] for v in obj.data.vertices for g in v.groups if g.group in index and g.weight > 0.0}


def _check(context, obj, src, dst, keep_weights: bool, rigs) -> None:
    """Refuse a garment that can't be refit from `src` to `dst` as it is."""
    if nail_maker.PROP in obj:                       # each nail on its own joint: the skin's weights would bend them
        raise Refused(f"{obj.name} were made with Make Nails, for the body of {src.name}: make the nails of "
                      f"{dst.name} with Make Nails")
    owner = bound_rig(obj, rigs)
    if owner is not None and owner != src:
        raise Refused(f"{obj.name} is bound to {owner.name}, not {src.name}: refit it from {owner.name}, or bind it to "
                      f"{src.name} first")
    if obj.parent is not None and obj.parent_type != "OBJECT":
        raise Refused(f"{obj.name} is parented to {obj.parent.name} by {obj.parent_type.title()}, which a pose moves: "
                      "parent it as an object")
    marked = [k for k in PREVIEW_MARKS if k in obj]
    if marked:
        raise Refused(f"{obj.name} is shown or hidden by a game LOD preview: stop the preview first")
    why = not_shown(context, obj) or bind._unfit(obj)
    if why:
        raise Refused(why)
    dst_names = {b.name for b in dst.data.bones}
    if not keep_weights:                             # the copy's binding removes the groups named after either's joints
        joints = dst_names | {b.name for b in src.data.bones}
        keys = obj.data.shape_keys
        masked = [kb.name for kb in (keys.key_blocks if keys else ()) if kb.vertex_group in joints]
        if masked:
            raise Refused(f"{obj.name}'s shape keys {_some(masked)} are masked by vertex groups named after joints, "
                          "which the copy's binding replaces: rename those groups first")
    else:                                            # the copy must deform on To's joints as the garment does on From's
        src_deform = {b.name for b in src.data.bones if b.use_deform}
        dst_deform = {b.name for b in dst.data.bones if b.use_deform}
        weighted = _joint_groups(obj, src_deform | dst_names)
        used = weighted & src_deform
        if not used:
            raise Refused(f"{obj.name} has no weights on the joints of {src.name} to keep: turn Keep Weights off to "
                          f"give it {dst.name}'s body weights")
        missing = sorted(used - dst_names)
        if missing:
            raise Refused(f"{obj.name} uses joints that {dst.name} doesn't have ({_some(missing)}): turn Keep Weights "
                          f"off to give it {dst.name}'s body weights")
        idle = sorted(used - dst_deform)
        if idle:
            raise Refused(f"{obj.name} uses joints that don't deform on {dst.name} ({_some(idle)}): turn Keep Weights "
                          f"off to give it {dst.name}'s body weights")
        gained = sorted((weighted & dst_deform) - src_deform)
        if gained:
            raise Refused(f"{obj.name}'s vertex groups {_some(gained)} don't move it on {src.name}, but are joints of "
                          f"{dst.name}, which would move its copy: rename them, or turn Keep Weights off")


def _parts(obj, group: str, co: np.ndarray, edges: np.ndarray, notes: list) -> np.ndarray:
    """(V,) the rigid part of each vertex: the separate parts of the mesh's vertices in the vertex group `group`
    (by edges, and by place: an imported mesh is often split at its seams); -1 outside it."""
    part = np.full(len(co), -1, np.int64)
    if not group:
        return part
    mask = bind._group_mask(obj, group)
    if mask is None:
        notes.append(f"{obj.name} has no {group} group: nothing on it is rigid")
        return part
    inside = mask > 0.0
    at = np.flatnonzero(inside)
    if len(at):
        sub = np.full(len(co), -1, np.int64)
        sub[at] = np.arange(len(at))
        part[at] = B.parts(co[at], sub[edges[inside[edges].all(axis=1)]])
    return part


def shape_count(obj) -> int:
    """How many shapes of a garment Planned works out: its shape keys, or its mesh."""
    keys = obj.data.shape_keys
    return len(keys.key_blocks) if keys else 1


def _copy(obj, name: str, made: list):
    """A copy of `obj` named `name`, with a mesh of its own, in the collections of `obj`. The report's colours of
    `obj` are left out. The copy is put in `made` as soon as it exists, for the caller to take it back if anything
    fails."""
    copy = obj.copy()
    made.append(copy)
    copy.data = obj.data.copy()
    copy.name = copy.data.name = name
    for coll in obj.users_collection:
        coll.objects.link(copy)
    penetration._unpaint(copy)
    return copy


def _ring_plan(context, dst, worn: list):
    """The rings among the garments (`worn`, fitted with Ring Fit) worked out on `dst`'s fingers as Fit Ring does
    (rings.Plan, which changes nothing until it is written): each with the options it was fitted with, those fitted
    together side by side again, as a stack of `dst`'s own. None without rings. Raises Refused."""
    if not worn:
        return None
    stacks: dict = {}
    for obj in worn:
        link = rings._link(obj)
        stacks.setdefault((link.get("rig"), int(link.get("stack", 0))), []).append(obj)
    plan, first = rings.Plan(context), rings._next_stack(context.scene)
    try:
        for i, together in enumerate(stacks.values()):
            together.sort(key=lambda o: (int(rings._link(o).get("order", 0)), o.name))
            plan.add_as_fitted(dst, together, first + i)
    except rings.Refused as e:
        raise Refused(str(e)) from None
    return plan


class Planned:
    """One garment worked out: where its vertices go, for its mesh and for each of its shape keys, in the copy's own
    space (`shapes`, the Basis or the mesh first), the copy's transform in To's rig space (`placed`), and each edge's
    stretch (new length over old, NaN for an edge of length 0). A shape key that moves no vertex takes the Basis's
    result. `done` is called after each shape, for the progress shown."""

    def __init__(self, obj, src, pair: Pair, rigid_group: str = "", loose_mm: float = LOOSE_MM,
                 smooth_mm: float = SMOOTH_MM, done=None):
        self.obj, self.notes = obj, []
        me = obj.data
        t = _rig_matrix(obj, src)
        if abs(np.linalg.det(t[:3, :3])) < 1e-12:
            raise Refused(f"{obj.name} has a scale of zero: fix its transform first")
        self.placed = t.copy()                       # where the copy stands from To's rig, in To's units
        self.placed[:3, 3] *= pair.scale
        back = np.linalg.inv(self.placed)
        keys = me.shape_keys
        shapes = [MIO.key_positions(kb, np.float64) for kb in keys.key_blocks] if keys else [MIO.positions(me, np.float64)]
        edges = MIO.edges(me)
        base = _apply(t, shapes[0])
        new0, dist0 = R.transfer(base, pair.nearest(base), pair.tris, pair.src, pair.dst, pair.scale)
        far = float(np.median(dist0)) * pair.mm if len(dist0) else 0.0
        if far > FAR_MM:
            self.notes.append(f"{obj.name} is {far:.0f} mm from {src.name}'s skin (the median of its vertices): check "
                              f"that it was made on {src.name}")
        lengths = np.linalg.norm(base[edges[:, 1]] - base[edges[:, 0]], axis=1) * pair.mm
        lengths = lengths[lengths > 0.0]
        time = R.time_for(smooth_mm, float(np.median(lengths)) if len(lengths) else 0.0)
        part = _parts(obj, rigid_group, shapes[0], edges, self.notes)
        self.shapes = []
        for k, co in enumerate(shapes):
            points = base if k == 0 else _apply(t, co)
            moved = np.any(points != base, axis=1)      # a key's points that aren't the Basis's are carried anew
            if k and not moved.any():                   # the same shape as the Basis: the same result
                self.shapes.append(self.shapes[0].copy())
                if done is not None:
                    done()
                continue
            new, dist = new0.copy(), dist0.copy()
            if moved.any():
                new[moved], dist[moved] = R.transfer(points[moved], pair.nearest(points[moved]), pair.tris, pair.src,
                                                     pair.dst, pair.scale)
            moves = R.smooth(new - points * pair.scale, edges, R.looseness(dist * pair.mm, loose_mm), time,
                             R.places(co))
            out = points * pair.scale + moves
            if (part >= 0).any():
                out = R.rigid(points, out, part, pair.scale)
            if k == 0:
                self.stretch = R.stretch(points, out, edges, pair.scale)
                self.edges = edges
            self.shapes.append(_apply(back, out))
            if done is not None:
                done()

    def make(self, dst, name: str, made: list):
        """A copy of the garment, with a mesh of its own, where the plan puts it from `dst`: in the collections of the
        garment, parented to `dst` with its whole transform from it (a non-uniform scale of the rig shears it, which
        no location, rotation and scale can). The report's colours of the garment are left out. The copy is put in
        `made` as soon as it exists, for the caller to take it back if anything fails."""
        copy = _copy(self.obj, name, made)
        me = copy.data
        if me.shape_keys is not None:
            for kb, co in zip(me.shape_keys.key_blocks, self.shapes):
                MIO.set_key_positions(kb, co)
        MIO.set_positions(me, self.shapes[0])
        me.update()
        placed = Matrix(self.placed.tolist())
        copy.parent = dst
        copy.parent_type = "OBJECT"
        copy.matrix_parent_inverse = placed @ copy.matrix_basis.inverted()     # its own location, rotation and scale
        copy.matrix_world = dst.matrix_world @ placed    # known now, before the view layer works it out again
        return copy


REBOUND = {"SURFACE_DEFORM", "MESH_DEFORM", "HOOK"}     # bound to their object as it was: they can't change object
# How a setting in these units changes with the units of length (speeds and accelerations are left to SIMULATIONS)
POWERS = {"LENGTH": 1, "AREA": 2, "VOLUME": 3}
# Sizes that Blender doesn't mark as such: (the struct, the setting): power
UNMARKED = {("DisplaceModifier", "strength"): 1, ("CollisionSettings", "thickness_outer"): 1,
            ("CollisionSettings", "thickness_inner"): 1, ("DynamicPaintBrushSettings", "paint_distance"): 1,
            ("DynamicPaintBrushSettings", "solid_radius"): 1, ("DynamicPaintBrushSettings", "smooth_radius"): 1,
            ("DynamicPaintSurface", "depth_clamp"): 1,
            ("ClothSettings", "internal_spring_max_length"): 1, ("ClothSettings", "target_volume"): 3}
# Simulations: between units, their speeds, forces and the scene's gravity don't follow the distances
SIMULATIONS = {"CLOTH", "SOFT_BODY", "COLLISION", "DYNAMIC_PAINT", "FLUID", "PARTICLE_SYSTEM"}
NESTED = 4                                             # how deep the settings a modifier holds are walked
LISTS = {("DynamicPaintCanvasSettings", "canvas_surfaces"), ("ParticleSystem", "targets")}   # lists of settings


def _is_id(prop, kinds=("Object",)) -> bool:
    return prop is not None and prop.type == "POINTER" and getattr(prop.fixed_type, "identifier", "") in kinds


def _settings(m):
    """(name, holder, property) for each setting of the modifier `m` and of the settings it holds: the structs its
    settings point at that aren't IDs (a Cloth's `settings` and `collision_settings`, their `effector_weights`, a
    Collision's `settings`), to a depth of NESTED, and the items of the LISTS (a Dynamic Paint canvas's surfaces).
    `name` is the setting's path from the modifier (`collision_settings.distance_min`), `holder` the struct it is in.
    A Geometry Nodes modifier's inputs are read by `_node_inputs`; what else it holds (bakes, panels) isn't walked."""
    seen = set()

    def walk(s, path, depth):
        key = (s.as_pointer(), s.bl_rna.identifier)
        if key in seen:
            return
        seen.add(key)
        owner = s.bl_rna.identifier
        for prop in s.bl_rna.properties:
            name = prop.identifier
            if name == "rna_type":
                continue
            yield path + name, s, prop
            if depth >= NESTED or m.type == "NODES":
                continue
            if prop.type == "POINTER":
                value = getattr(s, name, None)
                if value is not None and not isinstance(value, bpy.types.ID):
                    yield from walk(value, f"{path}{name}.", depth + 1)
            elif prop.type == "COLLECTION" and (owner, name) in LISTS:
                for i, item in enumerate(getattr(s, name)):
                    yield from walk(item, f"{path}{name}[{i}].", depth + 1)
    yield from walk(m, "", 0)


def _holder(m, name: str):
    """(the struct holding the setting `name`, a path from the modifier `m`; the setting's own name)."""
    head, _, attr = name.rpartition(".")
    return (m.path_resolve(head) if head else m), attr


def _node_inputs(m):
    """[(name, socket)] of a Geometry Nodes modifier's inputs, in a Blender that has `properties.inputs` (5.2 and 5.3
    have it; without a node tree, none); None in one that keeps them as ID properties of the modifier."""
    props = getattr(m, "properties", None)
    if props is None:
        return None
    inputs = getattr(props, "inputs", None)
    if inputs is None:
        return []
    return [(prop.identifier, socket) for prop in inputs.bl_rna.properties
            if prop.type == "POINTER" and prop.identifier != "rna_type"
            and (socket := getattr(inputs, prop.identifier, None)) is not None]


def _id_slots(m):
    """(slot, ID, fixed) for each object or collection the modifier `m` reads: in its settings and those it holds
    (`_settings`), and a Geometry Nodes modifier's inputs (`_node_inputs`). A slot is ("attr", path from the
    modifier), ("input", socket) or ("key", ID property); `fixed`: Blender doesn't let it change."""
    kinds = ("Object", "Collection")
    for name, holder, prop in _settings(m):
        if _is_id(prop, kinds) and (o := getattr(holder, prop.identifier, None)) is not None:
            yield ("attr", name), o, prop.is_readonly
    if m.type != "NODES":
        return
    inputs = _node_inputs(m)
    if inputs is not None:
        for name, socket in inputs:
            if _is_id(socket.bl_rna.properties.get("value"), kinds) and (o := socket.value) is not None:
                yield ("input", name), o, False
        return
    for key in _keys(m):
        if isinstance(o := m[key], (bpy.types.Object, bpy.types.Collection)):
            yield ("key", key), o, False


def _keys(m) -> list:
    """The ID properties of a modifier, where it can hold them."""
    try:
        return list(m.keys())
    except TypeError:                                # "this type doesn't support IDProperties"
        return []


def _ids_in_tree(tree, seen=None):
    """The objects and collections a node tree reads in its nodes (their inputs and settings), and in the groups it
    uses."""
    seen = set() if seen is None else seen
    if tree is None or tree in seen:
        return
    seen.add(tree)
    for node in tree.nodes:
        for sock in node.inputs:
            if isinstance(v := getattr(sock, "default_value", None), (bpy.types.Object, bpy.types.Collection)):
                yield v
        for prop in node.bl_rna.properties:
            if _is_id(prop, ("Object", "Collection")) and (v := getattr(node, prop.identifier, None)) is not None:
                yield v
        if node.type == "GROUP":
            yield from _ids_in_tree(node.node_tree, seen)


def _sizes(m):
    """(slot, power) for each setting of the modifier `m`, and of the settings it holds (`_settings`), in units of
    length (power 1), area (2) or volume (3): by Blender's units, or UNMARKED."""
    for name, holder, prop in _settings(m):
        if prop.type == "FLOAT" and not prop.is_readonly:
            power = POWERS.get(prop.unit, 0) or UNMARKED.get((holder.bl_rna.identifier, prop.identifier), 0)
            if power:
                yield ("attr", name), power
    if m.type != "NODES":
        return
    inputs = _node_inputs(m)
    if inputs is not None:
        for name, socket in inputs:
            value = socket.bl_rna.properties.get("value")
            if value is not None and value.type == "FLOAT" and not value.is_readonly and POWERS.get(value.unit):
                yield ("input", name), POWERS[value.unit]
    elif m.node_group is not None:                   # ID properties, typed by the tree's interface
        keys = set(_keys(m))
        for item in m.node_group.interface.items_tree:
            if (getattr(item, "item_type", "") == "SOCKET" and item.in_out == "INPUT" and item.identifier in keys
                    and (getattr(item, "subtype", "") in ("DISTANCE", "TRANSLATION")
                         or getattr(item, "bl_socket_idname", "").endswith(("Distance", "Translation")))):
                yield ("key", item.identifier), 1


def _path(m, slot) -> str:
    """The data path of a modifier's setting, from its object (a Collision's settings are the object's own:
    `collision.thickness_outer`)."""
    kind, name = slot
    if kind == "attr":
        holder, attr = _holder(m, name)
        return holder.path_from_id(attr)
    if kind == "input":
        return getattr(m.properties.inputs, name).path_from_id("value")
    return f'{m.path_from_id()}["{name}"]'


def _moving(idb) -> set[str]:
    """The data paths of an ID that its animation (its action, its NLA strips) or its drivers set, unmuted."""
    ad = idb.animation_data
    if ad is None:
        return set()
    curves = list(rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) or ())
    for track in ad.nla_tracks:
        if not track.mute:
            for strip in rig.nla_strips(track.strips):
                if not strip.mute:
                    curves += list(rig.slot_fcurves(strip.action, getattr(strip, "action_slot", None)) or ())
    return {fc.data_path for fc in list(curves) + list(ad.drivers) if not fc.mute}


def _resolves(idb, path: str) -> bool:
    try:
        idb.path_resolve(path)
    except Exception:                                # ValueError for a path the ID doesn't have
        return False
    return True


def _part(obj, part: str | None):
    """The object itself, its data or its shape keys."""
    if obj is None or part is None:
        return obj
    return obj.data if part == "data" else getattr(obj.data, "shape_keys", None)


def _get(m, slot):
    kind, name = slot
    if kind == "attr":
        return getattr(*_holder(m, name))
    return getattr(m.properties.inputs, name).value if kind == "input" else m[name]


def _set(m, slot, value) -> None:
    kind, name = slot
    if kind == "attr":
        setattr(*_holder(m, name), value)
    elif kind == "input":
        getattr(m.properties.inputs, name).value = value
    else:
        m[name] = value


def _scale(m, slot, factor: float) -> bool:
    """Multiply a setting by `factor`; False when the setting can't hold the value (out of its range)."""
    value = _get(m, slot)
    many = hasattr(value, "__len__")
    want = [v * factor for v in value] if many else value * factor
    _set(m, slot, want)
    got = _get(m, slot)
    return bool(np.allclose(list(got) if many else got, want, rtol=1e-6, atol=0.0))


def _driver_hosts(obj) -> dict:
    """The IDs of a mesh object whose drivers it carries: itself, its mesh and its shape keys."""
    hosts = {"object": obj, "mesh": obj.data, "key": obj.data.shape_keys}
    return {k: h for k, h in hosts.items() if h is not None and h.animation_data is not None}


def _set_driver(copy, kind: str, path: str, index: int, var: str, k: int, new) -> None:
    host = _driver_hosts(copy).get(kind)
    fc = host.animation_data.drivers.find(path, index=index) if host is not None else None
    if fc is not None and var in fc.driver.variables:
        fc.driver.variables[var].targets[k].id = new


class _Carried:
    """What a garment's copy changes so that it doesn't depend on From, worked out on the garment before anything is
    made: its modifiers (but its Armature ones), with the settings they hold (a Cloth's collision settings), and its
    drivers (on the object, its mesh and its shape keys). One that reads From's rig, body or head (with `heads`, the
    heads matched; a split head rig, To's head's rig), or their data or shape keys, reads To's; one that reads one of
    `garments` reads its copy. Settings of its modifiers in lengths are multiplied by `scale`, for To's units. Raises
    Refused for a modifier on (in the viewport or in renders) or a driver not muted that reads another object of
    From's (under its rig, at any depth), a collection holding one, an object of From's inside a node tree (which the
    copy shares), or a joint or a property To's match doesn't have; for a modifier on bound to one of From's objects
    (REBOUND), or reading one in a setting Blender doesn't let change: the copy would follow From; and, between units,
    for a distance that animation or a driver sets. Those turned off are left as they are, and named."""

    def __init__(self, obj, src: _Skin, dst: _Skin, heads: bool, garments, scale: float):
        self.obj, self.src, self.dst = obj, src.arm, dst.arm
        self.changes, self.left, self.left_drivers = [], set(), set()
        self.retargeted, self.drivers, self.scaled, self.unsure = set(), 0, set(), set()
        head_rig = src.head.parent if src.head is not None else None
        self.owners = {src.arm} | ({head_rig} if head_rig is not None else set())
        self.match = {src.arm: dst.arm, src.body: dst.body}
        if heads:
            self.match[src.head] = dst.head
            if head_rig not in (None, src.arm) and dst.head.parent is not None:   # a split head rig, To's head's
                self.match[head_rig] = dst.head.parent
        self.match.update({g: g for g in garments})
        mods = [m for m in obj.modifiers if m.type != "ARMATURE"]
        if src.arm != dst.arm:
            for m in mods:
                self._modifier(m)
            self._read_drivers()
        if scale != 1.0:
            moving = _moving(obj)
            for m in mods:
                for slot, power in _sizes(m):
                    if _path(m, slot) in moving:
                        raise Refused(f"{obj.name}'s modifier {m.name} has its {slot[1]} animated or driven: its copy "
                                      f"can't have it in {dst.arm.name}'s units. Remove or mute that animation or "
                                      "driver, or refit to a character in the same units")
                    self.changes.append(lambda copy, find, m=m.name, slot=slot, f=scale ** power:
                                        _scale(copy.modifiers[m], slot, f) or f"{m}: {slot[1]}")
                    self.scaled.add(m.name)
                if m.type == "NODES" or m.type in SIMULATIONS or getattr(m, "texture", None) is not None:
                    self.unsure.add(m.name)

    def _under(self, o) -> bool:
        """Whether `o` is From's: its rig, under it at any depth, or deformed by it without being parented to it (an
        active Armature modifier on it, or on an object it is under)."""
        while o is not None:
            if o in self.owners or any(m.object in self.owners for m in bind._active_armatures(o)):
                return True
            o = o.parent
        return False

    def _theirs(self, o) -> bool:
        return o in self.match or self._under(o)

    def _cannot(self, m, on: bool, why: str) -> None:
        if on:
            raise Refused(f"{self.obj.name}'s modifier {m.name} {why}")
        self.left.add(m.name)

    def _modifier(self, m) -> None:
        on = m.show_viewport or m.show_render
        src, dst = self.src.name, self.dst.name
        for slot, o, fixed in _id_slots(m):
            if isinstance(o, bpy.types.Collection):
                if any(self._under(x) for x in o.all_objects):
                    self._cannot(m, on, f"reads the collection {o.name}, which holds objects of {src}: point it at "
                                 "another collection, apply it or turn it off, then refit")
                continue
            if not self._theirs(o):
                continue
            new = self.match.get(o)
            if fixed:
                self._cannot(m, on, f"reads {o.name}, of {src}, in a setting that can't be changed ({slot[1]}): apply "
                             "it or turn it off, then refit")
            elif m.type in REBOUND:
                what = o.name if o == self.src else f"{o.name}, of {src},"
                self._cannot(m, on, f"is bound to {what} and can't be bound to {dst} or its objects: apply it or turn "
                             "it off, then refit")
            elif new is None:
                self._cannot(m, on, f"reads {o.name}, of {src}, which has no match on {dst}: point it at another "
                             "object, apply it or turn it off, then refit")
            else:
                self.changes.append(lambda copy, find, m=m.name, slot=slot, new=new:
                                    _set(copy.modifiers[m], slot, find(new)))
                self.retargeted.add(m.name)
        if m.type == "NODES":
            for o in _ids_in_tree(m.node_group):
                if (self._theirs(o) if isinstance(o, bpy.types.Object)
                        else any(self._under(x) for x in o.all_objects)):
                    self._cannot(m, on, f"reads {o.name}, of {src}, inside its node tree {m.node_group.name}, which "
                                 f"its copy shares: make the tree read it through an input of the modifier, which "
                                 f"Refit points at {dst}'s, or turn the modifier off, then refit")
                    break

    def _owner(self, idb) -> tuple:
        """(object, part) for a driver's target: the object itself (part None), or the object whose data ("data") or
        shape keys ("keys") it is, looked for among From's matched objects first, then among From's, then among all
        (several objects can share a data block); (None, None) for another kind of ID."""
        if idb is None:
            return None, None
        if isinstance(idb, bpy.types.Object):
            return idb, None

        def part_of(o):
            if o.data is not None and o.data == idb:
                return "data"
            return "keys" if getattr(o.data, "shape_keys", None) == idb else None
        for group in (list(self.match), [o for o in bpy.data.objects if self._under(o)], bpy.data.objects):
            for o in group:
                if (part := part_of(o)) is not None:
                    return o, part
        return None, None

    def _read_drivers(self) -> None:
        for kind, host in _driver_hosts(self.obj).items():
            for fc in host.animation_data.drivers:
                for var in fc.driver.variables:
                    for k, t in enumerate(var.targets):
                        o = t.id
                        owner, part = self._owner(o)
                        if owner is None or not self._theirs(owner):
                            continue
                        new = self.match.get(owner)
                        there = _part(new, part)
                        bone = t.bone_target if var.type != "SINGLE_PROP" else ""
                        if there is None:
                            why = f"reads {o.name}, of {self.src.name}, which has no match on {self.dst.name}"
                        elif bone and new.type == "ARMATURE" and bone not in new.data.bones:
                            why = f"reads the joint {bone}, which {new.name} doesn't have"
                        elif var.type == "SINGLE_PROP" and t.data_path and not _resolves(there, t.data_path):
                            why = f"reads {t.data_path} of {o.name}, which {there.name} doesn't have"
                        else:
                            self.changes.append(lambda copy, find, kind=kind, path=fc.data_path, i=fc.array_index,
                                                var=var.name, k=k, new=new, part=part:
                                                _set_driver(copy, kind, path, i, var, k, _part(find(new), part)))
                            self.drivers += 1
                            continue
                        if not fc.mute:
                            raise Refused(f"{self.obj.name}'s driver of {fc.data_path} {why}: mute it or point it at "
                                          "another object, then refit")
                        self.left_drivers.add(fc.data_path)

    def apply(self, copy, find) -> list[str]:
        """Change the copy; notes on what was changed, and what wasn't."""
        failed = [r for change in self.changes if isinstance(r := change(copy, find), str)]
        notes, src, dst = [], self.src.name, self.dst.name
        if self.retargeted:
            notes.append(f"{copy.name}'s modifiers {_some(sorted(self.retargeted))} read {dst}'s objects in place of "
                         f"{src}'s")
        if self.drivers:
            notes.append(f"{copy.name}'s drivers read {dst}'s objects in place of {src}'s")
        if self.left:
            notes.append(f"{copy.name}'s modifiers {_some(sorted(self.left))}, off, still read {src}'s objects: "
                         f"point them at {dst}'s before turning them on")
        if self.left_drivers:
            notes.append(f"{copy.name}'s drivers of {_some(sorted(self.left_drivers))}, muted, still read {src}'s "
                         "objects")
        if self.scaled:
            notes.append(f"{copy.name}'s modifiers {_some(sorted(self.scaled))} have their distances in {dst}'s "
                         "units")
        if failed:
            notes.append(f"{copy.name}'s settings {_some(failed)} can't hold their distances in {dst}'s units, past "
                         "what Blender allows them: they are at its limit, check them")
        if self.unsure:
            notes.append(f"{copy.name}'s modifiers {_some(sorted(self.unsure))} may hold sizes or rates that weren't "
                         f"changed for {dst}'s units (in a node tree, a texture or a simulation): check them")
        return notes


def _remove(copies) -> None:
    for c in copies:
        me = c.data
        bpy.data.objects.remove(c)
        if me is not None and not me.users:
            bpy.data.meshes.remove(me)


def _name_for(arm) -> str:
    """The character's name, from its rig's: `Ada_rig` or `Ada_body_rig` give `Ada`."""
    for end in ("_body_rig", "_rig"):
        if arm.name.endswith(end) and len(arm.name) > len(end):
            return arm.name[:-len(end)]
    return arm.name


def _link_of(obj) -> dict | None:
    """What Bind to Garment recorded on `obj`, as a dict, or None."""
    link = garment._link(obj)
    return {k: link[k] for k in link.keys()} if link is not None else None


def _follow(context, dst, links: dict, made: dict, cap: int) -> list[str]:
    """Bind each copy of a piece again to the copy of its garment, as Bind to Garment does, with the options it was
    bound with (`links`: {copy: what was recorded on the piece}) but no more joints per vertex than `cap`, the refit's
    (its Influences per Vertex, or the body DNA's limit), each after the one it sits on (garment.Plan). Notes: a piece whose garment wasn't refit with it keeps To's body
    weights; when one can't be bound, or pieces follow each other in a loop (a link made by hand), they all do."""
    notes, on = [], {}
    for c, link in links.items():
        g = link.get("garment")
        if g in made:
            on[c] = made[g]
        elif g is not None:
            notes.append(f"{c.name} has {dst.name}'s body weights, and no longer follows {g.name}: refit the garment "
                         "with it, or bind it to a garment with Bind to Garment")

    def leads(c) -> list:                           # the piece, the one it sits on, and so on; Refused on a loop
        out = []
        while c in on:
            if c in out:
                loop = sorted(o.name for o in out[out.index(c):])
                raise garment.Refused(f"{', '.join(loop)} follow each other in a loop: bind one of them to another "
                                      "garment or to the body")
            out.append(c)
            c = on[c]
        return out
    if not on:
        return notes
    context.view_layer.update()                      # the copies, new to the view layer, are in its list now
    dna = bind.dna_influences(bind.character_mesh(dst, "body") or bind.character_mesh(dst, "head"))
    plan = garment.Plan(context)
    try:
        depth = {c: len(leads(c)) for c in on}
        for c in sorted(on, key=lambda c: (depth[c], c.name)):
            own = int(links[c].get("influences", 0))        # 0: the DNA's limit, as Bind to Garment reads it
            if (own or dna) > cap:
                own = cap
            plan.add(c, on[c], bool(links[c].get("same_per_part", True)), own)
            if c in on.values():                         # others sit on it: they read its new weights
                plan.expect(c)
    except garment.Refused as e:
        return notes + [f"{_some(sorted(c.name for c in on))} keep {dst.name}'s body weights, and don't follow their "
                        f"garments' copies: {e}"]
    plan.write()
    return notes


def refit(context, src, dst, garments, *, keep_weights: bool = False, from_head: bool = False,
          max_influences: int = 0, rigid_group: str = "", loose_mm: float = LOOSE_MM,
          smooth_mm: float = SMOOTH_MM, progress=None) -> tuple[list, list[Planned], int, list[str]]:
    """Copy `garments`, made on `src`'s body, onto `dst`'s, and bind the copies to `dst`. Returns (the copies, their
    plans, the joints kept per vertex (0 with Keep Weights), notes). Raises Refused, making nothing. `progress` is
    called with the share of the work done, 0 to 1, as the garments' shapes are worked out. A ring fitted with Ring
    Fit isn't worked out as a garment, which would stretch with the skin's weights: its copy, after the garments' in
    the copies and without a plan, is fitted on `dst`'s finger (`_ring_plan`)."""
    rigs = bind.body_rigs(context.scene)
    for arm in dict.fromkeys((src, dst)):
        why = not_shown(context, arm)
        if why:
            raise Refused(why)
        try:
            arm.matrix_world.inverted()
        except ValueError:
            raise Refused(f"{arm.name} has a scale of zero: fix its transform first") from None
    for obj in garments:
        _check(context, obj, src, dst, keep_weights, rigs)
    skin_a, skin_b = _Skin(context, src), _Skin(context, dst)
    if from_head and not keep_weights and (skin_b.head is None or skin_b.head.parent != dst):
        raise Refused(f"{dst.name} holds no head skin mesh (head_lod<n>_mesh): to copy weights from the head, "
                      "assemble the head and the body with Combine Skeletons, or turn Copy From Head Too off")
    pair = Pair(skin_a, skin_b)
    carried = {obj: _Carried(obj, skin_a, skin_b, pair.heads, garments, pair.scale) for obj in garments}
    worn = [obj for obj in garments if rings._link(obj) is not None]
    cloth = [obj for obj in garments if obj not in worn]
    fitted = _ring_plan(context, dst, worn)
    total, count = sum(shape_count(obj) for obj in cloth), [0]

    def done():
        count[0] += 1
        if progress is not None:
            progress(count[0] / total)
    plans = [Planned(obj, src, pair, rigid_group, loose_mm, smooth_mm, done) for obj in cloth]
    notes = pair.notes + [n for p in plans for n in p.notes] + (fitted.notes if fitted is not None else [])

    suffix = _name_for(dst)
    copies = []
    try:
        for p in plans:
            p.make(dst, f"{p.obj.name}_{suffix}", copies)
        for obj in worn:
            _copy(obj, f"{obj.name}_{suffix}", copies)
        made = dict(zip(cloth + worn, copies))
        for obj, c in made.items():
            notes += carried[obj].apply(c, lambda o: made.get(o, o))
        bound = copies[:len(cloth)]                         # the garments' copies; the rings' go on their joints
        if keep_weights:
            cap = 0
            inverse = dst.matrix_world.inverted()
            for c in bound:
                bind._attach(c, dst, inverse)
                link = c.get(bind.PROP_GARMENT)
                lead = link.get("garment") if hasattr(link, "get") else None
                if lead in made:                            # the piece follows the copy of its garment
                    c[bind.PROP_GARMENT]["garment"] = made[lead]
                elif link is not None:
                    del c[bind.PROP_GARMENT]
                    if lead is not None:
                        notes.append(f"{c.name} keeps its weights, but no longer follows {lead.name}: refit the "
                                     "garment with it, or bind it to the copy's garment")
        else:
            src_joints = {b.name for b in src.data.bones}
            for c in bound:                                 # the old rig's joints make way for the new rig's
                for vg in [vg for vg in c.vertex_groups if vg.name in src_joints]:
                    c.vertex_groups.remove(vg)
            links = {c: link for c in bound if (link := _link_of(c)) is not None}      # binding removes them
            world = np.array(dst.matrix_world, np.float64)       # the skins validated, placed by To's rig as it stands
            skins = [(o, _apply(world, _Skin.rest(o))) for o in [skin_b.body] + ([skin_b.head] if from_head else [])]
            cap = 0
            if bound:
                _, cap, more = bind.bind_meshes(dst, bound, from_head=from_head, max_influences=max_influences,
                                                skins=skins)
                notes += more + _follow(context, dst, links, made, cap)
        if fitted is not None:                              # each ring's copy on its finger of To, and To's from now on
            fitted.write(made)
    except BaseException as e:                         # nothing is left made
        names = [(c.name, p.obj.name) for c, p in zip(copies, plans)]
        _remove(copies)
        if isinstance(e, bind.Refused):
            why = str(e).removesuffix(". Nothing was changed")
            for made_as, name in sorted(names, key=lambda n: -len(n[0])):     # the copies are gone: name the garments
                why = why.replace(made_as, f"the copy of {name}")
            raise Refused(why) from None
        raise
    return copies, plans, cap, notes


# ---------------------------------------------------------------- the operator

def _rig_names(self, context, edit_text):
    """What From and To offer: the scene's rigs that hold an assembled body."""
    return [a.name for a in bind.body_rigs(context.scene)]


class MFB_OT_refit_to_character(bpy.types.Operator):
    """Copy the selected garments, made on one character, onto another character's body, at the same distance from its
    skin, and bind the copies to its rig. The garments themselves don't change"""
    bl_idname = "mfb.refit_to_character"
    bl_label = "Refit to Character"
    bl_options = {"REGISTER", "UNDO"}

    source: StringProperty(name="From", options={"SKIP_SAVE"}, search=_rig_names,
                           description="The character the garments were made on (by default, the rig they are bound "
                                       "to)")
    target: StringProperty(name="To", options={"SKIP_SAVE"}, search=_rig_names,
                           description="The character to fit them to. Its LOD 0 body must have the same faces, in the "
                                       "same vertex order")
    keep_weights: BoolProperty(
        name="Keep Weights", default=False,
        description="The copies keep the garments' own weights (painted by hand) instead of taking the new body's. "
                    "The new rig must deform with every joint they use")
    from_head: BoolProperty(
        name="Copy From Head Too",
        description="Without Keep Weights: vertices nearer the head than the body take the head's weights, face "
                    "joints included. Needs a character assembled with Combine Skeletons")
    max_influences: IntProperty(
        name="Influences per Vertex", default=0, min=0, max=32,
        description="Without Keep Weights: joints kept per vertex, the largest weights first. 0: the body DNA's limit "
                    f"({bind.DEFAULT_INFLUENCES} when it gives none)")
    rigid_group: StringProperty(
        name="Rigid Parts", default="",
        description="A vertex group: each separate part of a garment's vertices in it (buttons, buckles, armour "
                    "plates) is moved and turned as a whole. Blank: none")
    loose_mm: FloatProperty(
        name="Loose At (mm)", default=LOOSE_MM, min=0.0, soft_max=100.0,
        description="How far from the skin cloth counts as loose: there its moves are smoothed fully, less and less "
                    "nearer the skin, not at all on it. 0: smoothed fully everywhere")
    smooth_mm: FloatProperty(
        name="Smooth Over (mm)", default=SMOOTH_MM, min=0.0, soft_max=200.0,
        description="How far along the garment the moves of loose cloth are smoothed, so that it doesn't tear where "
                    "neighbouring vertices sit on different limbs (a skirt between the legs). 0: no smoothing")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        rigs = bind.body_rigs(context.scene)
        garments, _ = bind._targets(context.selected_objects)
        if not self.source:
            src = source_rig(rigs, garments)
            self.source = src.name if src else ""
        if not self.target:
            others = [a for a in rigs if a.name != self.source]
            active = context.active_object
            dst = active if active in others else (others[0] if len(others) == 1 else None)
            self.target = dst.name if dst else ""
        return context.window_manager.invoke_props_dialog(self, width=380)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "source", icon="ARMATURE_DATA")
        layout.prop(self, "target", icon="ARMATURE_DATA")
        layout.prop(self, "keep_weights")
        col = layout.column()
        col.active = not self.keep_weights
        col.prop(self, "from_head")
        col.prop(self, "max_influences")
        active = context.active_object
        if active is not None and active.type == "MESH":
            layout.prop_search(self, "rigid_group", active, "vertex_groups")
        else:
            layout.prop(self, "rigid_group")
        col = layout.column(align=True)
        col.prop(self, "loose_mm")
        col.prop(self, "smooth_mm")

    def execute(self, context):
        garments, skipped = bind._targets(context.selected_objects)
        nails = [o for o in garments if nail_maker.PROP in o]       # made for one body, each nail on its own joint
        skipped += [f"{o.name} were left out: Make Nails makes the other character's" for o in nails]
        garments = [o for o in garments if o not in nails]
        if not garments:
            self.report({"ERROR"}, "Select the garments to refit" + (f" ({'; '.join(skipped)})" if skipped else ""))
            return {"CANCELLED"}
        rigs = bind.body_rigs(context.scene)
        src = next((a for a in rigs if a.name == self.source), None) if self.source else source_rig(rigs, garments)
        if src is None:
            self.report({"ERROR"}, f"{self.source} is not a rig with an assembled body in this scene" if self.source
                        else "Pick the character the garments were made on (From)")
            return {"CANCELLED"}
        dst = next((a for a in rigs if a.name == self.target), None)
        if dst is None:
            self.report({"ERROR"}, f"{self.target} is not a rig with an assembled body in this scene" if self.target
                        else "Pick the character to fit the garments to (To)")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0.0, 1.0)
        try:
            copies, plans, cap, notes = refit(context, src, dst, garments, keep_weights=self.keep_weights,
                                              from_head=self.from_head, max_influences=self.max_influences,
                                              rigid_group=self.rigid_group, loose_mm=self.loose_mm,
                                              smooth_mm=self.smooth_mm, progress=wm.progress_update)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was made")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        for o in context.selected_objects:
            o.select_set(False)
        for c in copies:
            try:
                c.select_set(True)
            except RuntimeError:                         # not in this view layer
                pass
        context.view_layer.objects.active = copies[0]

        count = sum(len(c.data.vertices) for c in copies)
        msg = [f"Refit {len(copies)} garment{'s' if len(copies) > 1 else ''} ({count} vertices) from {src.name} to "
               f"{dst.name}"]
        ratios = []
        for p, c in zip(plans, copies):
            if np.isfinite(p.stretch).any():
                ratios += [(p.stretch[i], c.name, p.edges[i]) for i in (np.nanargmin(p.stretch), np.nanargmax(p.stretch))]
        if ratios:
            lo, hi = min(ratios, key=lambda r: r[0]), max(ratios, key=lambda r: r[0])
            msg.append(f"edges stretch from {lo[0]:.2f} to {hi[0]:.2f} times their length (the most: {hi[1]}, edge "
                       f"{int(hi[2][0])}-{int(hi[2][1])})")
        if plans:
            msg.append("with their own weights" if self.keep_weights
                       else f"bound with {dst.name}'s body weights, up to {cap} joints per vertex")
        on_fingers = [c.name for c in copies[len(plans):]]
        if on_fingers:                                   # the rings' copies, which have no plan
            msg.append(f"{_some(on_fingers)} fitted on {dst.name}'s finger{'s' if len(on_fingers) > 1 else ''} as Fit "
                       "Ring does, each weighted to one joint")
        self.report({"WARNING"} if notes or skipped else {"INFO"}, "; ".join(msg + skipped + notes))
        return {"FINISHED"}


def draw_panel(layout, context, rigs, selected: int) -> None:
    """Refit to Character, in the Bind to Body panel."""
    row = layout.row()
    row.enabled = bool(rigs) and selected > 0
    row.operator(MFB_OT_refit_to_character.bl_idname, icon="MOD_SHRINKWRAP")


CLASSES = (MFB_OT_refit_to_character,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

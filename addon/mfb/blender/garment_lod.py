"""Garment LODs (Character Assembler > Bind to Body): lower levels of detail for clothes bound to a character.

For each selected garment bound to a character's rig (Bind to Body, or Bind to Garment for a small piece), and each
level 1 to n, a copy named `<garment>_LOD<n>` is made:
1. Reduced: the garment as its shape keys put it, through Blender's Decimate (Collapse) to a share of its faces. With
   Keep Seams and Borders the vertices on an open border, a UV seam, a marked seam or a material edge are kept where
   they are (core/garment_lod.protected_vertices, as a vertex group Decimate leaves alone).
2. Weighted: each vertex takes the weights of the full garment at its nearest point (bind.Surface), then the weight of
   a joint that the body's level drops moves to the nearest joint above it that the level keeps (the joints each LOD
   keeps are in the body DNA, and in the head DNA for face joints), then the weights are cut to that level's number of
   joints per vertex (its body mesh's, in the body DNA) and normalized.
3. Pushed out: vertices under that level's body are moved above it by a gap, and the cloth around with them
   (core/pushout, the maths of Push Out, here at rest). The level's body is the one assembled, else the one in the
   body DNA, placed as the assembled LOD 0 body is.
4. Bound to the rig as the garment is, in the character's collection for that LOD (made, and hidden, if it has none).

The copies carry PROP_LOD and no shape keys. Making a garment's LODs again replaces those made before. Export to
Unreal's LOD Files writes each level to `<name>_LOD<n>.fbx` (export_ue.py), and leaves them out otherwise.
Everything is worked out before the scene changes: a refusal changes nothing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, IntProperty

from . import meshio as MIO
from ..core import bind as B
from ..core import garment_lod as G
from ..core import pushout as U
from ..dna.reader import read_dna
from . import bind, game_lod, garment_atlas, rig
from . import penetration as PB
from .build import PROP_MESH_INDEX, PROP_ROLE, ensure_collection

# on a copy: {"source": the garment, "lod": its level, "ratio": the share asked, "uv_atlas": the UV map of the garment's
# atlas, if Garment Atlas had packed it}
PROP_LOD = "mfb_garment_lod"
PROP_COLLECTION_LOD = "mfb_lod"     # on a character's LOD collection (assemble._lod_collection)
KEEP_GROUP = "_mfb_lod_keep"        # the vertex group Decimate leaves alone, on the temporary object only
MAX_LEVELS = G.MAX_LODS - 1


class Refused(Exception):
    """Why the LODs can't be made; nothing is changed."""


# ---------------------------------------------------------------- what a mesh is

def lod_record(obj):
    rec = obj.get(PROP_LOD) if obj.type == "MESH" else None
    return rec if hasattr(rec, "keys") and "lod" in rec.keys() else None


def source_of(obj):
    """The garment a LOD copy was made from (None if deleted), or None for a mesh that isn't a copy."""
    rec = lod_record(obj)
    return rec.get("source") if rec is not None else None


def mesh_lod(obj) -> int:
    """The level of detail a mesh is for: a copy's level, a character mesh's (its LOD collection, else its name), else
    0."""
    rec = lod_record(obj)
    if rec is not None:
        return int(rec["lod"])
    role = obj.get(PROP_ROLE)
    if role and PROP_MESH_INDEX in obj:
        lod = PB.mesh_lod(obj, role)
        if lod is None:
            m = re.search(r"_lod(\d+)_", obj.data.name)
            lod = int(m.group(1)) if m else 0
        return int(lod)
    return 0


def copies_of(garment) -> list:
    return [o for o in bpy.data.objects if o.type == "MESH" and source_of(o) == garment]


def rig_of(obj):
    """The character rig an active Armature modifier of `obj` deforms it with, or None."""
    for m in bind._active_armatures(obj):
        if m.object is not None and bind.character_mesh(m.object, "body") is not None:
            return m.object
    return None


# ---------------------------------------------------------------- the body's levels

@dataclass
class Level:
    lod: int
    ratio: float                     # the body's triangles at this level over its LOD 0's
    cap: int                         # its body mesh's joints per vertex
    mesh: int                        # its body mesh, in the body DNA
    joints: set = field(default_factory=set)   # what it keeps, of the body DNA's and the head DNA's joints


@dataclass
class Body:
    dna: object
    levels: list                     # LOD 1 first
    known: set                       # every joint the body and head DNA name


def _body_mesh(dna, lod: int) -> int:
    d = dna.definition
    ms = [int(m) for m in d.lod_meshes.for_lod(lod)]
    named = [m for m in ms if d.mesh_names[m].startswith("body")]
    return (named or sorted(ms, key=lambda m: -len(dna.meshes[m].positions)))[0]


def body_of(arm) -> Body:
    """The levels of the character's body, from its body DNA (and its head DNA's joints). Raises Refused."""
    from .export_ue import body_dna_path
    path = body_dna_path(arm)
    if not path:
        raise Refused(f"{arm.name} has no body DNA: garment LODs follow the body's levels, so assemble the character "
                      "with a body")
    try:
        dna = read_dna(path, blend_shapes=False)
    except Exception as exc:
        raise Refused(f"Can't read {arm.name}'s body DNA {path} ({exc}): nothing was changed") from exc
    d = dna.definition
    head, head_path = None, arm.get("mfb_head_dna")
    if head_path:
        try:
            head = read_dna(head_path, geometry=False, blend_shapes=False).definition
        except Exception:
            head = None                              # its face joints are then kept as they are
    known = set(d.joint_names) | (set(head.joint_names) if head else set())
    first = _body_mesh(dna, 0)
    levels = []
    for lod in range(1, dna.descriptor.lod_count):
        mi = _body_mesh(dna, lod)
        joints = {d.joint_names[int(j)] for j in d.lod_joints.for_lod(lod)}
        if head is not None:
            hl = min(lod, len(head.lod_joints.lods) - 1)
            joints |= {head.joint_names[int(j)] for j in head.lod_joints.for_lod(hl)}
        ratio = G.ratios([sum(len(f) - 2 for f in dna.meshes[k].faces) for k in (first, mi)])   # in triangles
        levels.append(Level(lod, ratio[0] if ratio else 1.0, int(dna.meshes[mi].max_influences)
                            or bind.DEFAULT_INFLUENCES, mi, joints))
    return Body(dna, levels, known)


def _world(arm, co_local) -> np.ndarray:
    m = np.array(arm.matrix_world, np.float64)
    return np.asarray(co_local, np.float64) @ m[:3, :3].T + m[:3, 3]


def _flip(arm_or_obj, tris) -> np.ndarray:
    """Triangles wound outward in world space: a mirroring transform turns them inside out."""
    return tris[:, ::-1].copy() if np.linalg.det(np.array(arm_or_obj.matrix_world)[:3, :3]) < 0 else tris


class _Skin(PB.SkinSurface):
    """The Penetration Report's skin surface, from points and triangles in world space (a level's body, at rest)."""

    def __init__(self, points, tris, groups, mm: float):        # noqa: D107 (no scene to read)
        self.points, self.tris, self.groups, self.mm = points, tris, groups, mm


def skin_at(context, arm, body: Body, level: Level) -> tuple[_Skin, str, str]:
    """The skin of a level, at rest in world space: its body and head meshes assembled on the rig, else its body from
    the body DNA (placed as the assembled LOD 0 body is). Returns (skin, what it is made of, a note or "")."""
    mine = [o for o in arm.children if o.type == "MESH" and o.get(PROP_ROLE) in ("body", "head")
            and PROP_MESH_INDEX in o and rig.PROP_PREVIEW_MESH not in o and mesh_lod(o) == level.lod]
    meshes = [o for o in mine if o.data.name.split(".")[0] in (f"body_lod{level.lod}_mesh",
                                                                 f"head_lod{level.lod}_mesh")]
    body_obj = next((o for o in meshes if o.get(PROP_ROLE) == "body"), None)
    points, tris, groups, note = [], [], [], ""
    if body_obj is None:                             # from the DNA, in the space the character was assembled in
        dna = body.dna
        built = [o for o in arm.children if o.type == "MESH" and o.get(PROP_ROLE) == "body" and PROP_MESH_INDEX in o]
        space = game_lod._space(dna, built)
        src = dna.meshes[level.mesh]
        p = _world(arm, space.points(src.positions))
        t = _flip(arm, G.fan([src.layout_positions[f] for f in src.faces]))
        points.append(p)
        tris.append(t)
        what = f"body LOD {level.lod} from the body DNA"
        zero = bind.character_mesh(arm, "body")
        mi0 = int(zero[PROP_MESH_INDEX]) if zero is not None and PROP_MESH_INDEX in zero else -1
        same = 0 <= mi0 < len(dna.meshes) and zero is not None
        if same and len(dna.meshes[mi0].positions) == len(zero.data.vertices):
            off = np.linalg.norm(bind._world_points(zero) - _world(arm, space.points(dna.meshes[mi0].positions)),
                                 axis=1).max(initial=0.0) * PB.mm_per_unit(context)
            if off > 1.0:
                note = (f"the body's lower levels come from its DNA, which differs from the LOD 0 body in Blender by "
                        f"up to {off:.0f} mm: assemble the character with its lower LODs for garment LODs that follow "
                        "the body in Blender")
    else:
        meshes = [body_obj] + [o for o in meshes if o.get(PROP_ROLE) == "head"]
        what = " and ".join(o.name for o in meshes)
    base = sum(len(p) for p in points)
    for g, o in enumerate(meshes if body_obj is not None else ()):
        p = bind._world_points(o)
        points.append(p)
        tris.append(_flip(o, bind._triangles(o)) + base)
        base += len(p)
    groups = np.concatenate([np.full(len(p), g) for g, p in enumerate(points)])
    return _Skin(np.concatenate(points), np.concatenate(tris), groups, PB.mm_per_unit(context)), what, note


# ---------------------------------------------------------------- one copy

def _protected(me) -> np.ndarray:
    n_loops = len(me.loops)
    seams = MIO.read(me.edges, "use_seam", dtype=bool)
    uvs = [MIO.read(uv.data, "uv", 2) for uv in me.uv_layers]
    return G.protected_vertices(len(me.vertices), MIO.edges(me), MIO.read(me.loops, "vertex_index", dtype=np.int64),
                                MIO.read(me.loops, "edge_index", dtype=np.int64),
                                np.repeat(np.arange(len(me.polygons)),
                                          MIO.read(me.polygons, "loop_total", dtype=np.int64)) if n_loops else
                                np.zeros(0, np.int64),
                                MIO.read(me.polygons, "material_index", dtype=np.int64), uvs, seams)


def reduce(context, garment, ratio: float, keep: bool):
    """A new mesh: the garment as its shape keys put it, with no shape keys, reduced to `ratio` of its faces by
    Decimate (Collapse). With `keep`, the vertices on borders, UV and marked seams and material edges stay where they
    are. Returns (mesh, vertices kept in place)."""
    me = garment.data.copy()
    tmp = bpy.data.objects.new("_mfb_lod_reduce", me)
    context.scene.collection.objects.link(tmp)
    try:
        co = bind._shaped_points(garment)
        if me.shape_keys is not None:
            tmp.shape_key_clear()
        MIO.set_positions(me, co)
        me.update()
        kept = 0
        if keep:
            protect = np.flatnonzero(_protected(me))
            kept = len(protect)
            if kept:
                tmp.vertex_groups.new(name=KEEP_GROUP).add(protect.tolist(), 1.0, "REPLACE")
        mod = tmp.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = float(ratio)
        mod.use_collapse_triangulate = False
        if kept:                                     # weight 1, inverted: those vertices aren't collapsed
            mod.vertex_group = KEEP_GROUP
            mod.invert_vertex_group = True
            mod.vertex_group_factor = 1000.0
        dg = context.evaluated_depsgraph_get()
        dg.update()
        out = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        return out, kept
    finally:
        bpy.data.objects.remove(tmp)
        bpy.data.meshes.remove(me)


def triangles(me) -> int:
    """How many triangles a mesh's faces make: what Decimate's ratio counts."""
    return len(me.loops) - 2 * len(me.polygons)


def _parents(arm) -> np.ndarray:
    bones = arm.data.bones
    index = {b.name: i for i, b in enumerate(bones)}
    return np.array([index[b.parent.name] if b.parent else -1 for b in bones], np.int64)


def weigh(garment, me, matrix, arm, level: Level, known: set, cap: int):
    """The weights of the reduced mesh `me` (placed by `matrix`): the full garment's at each vertex's nearest point,
    moved off the joints the level drops, cut to `cap` joints per vertex. Returns (rows, joints, weights, names,
    vertices without weight)."""
    names = [b.name for b in arm.data.bones]
    index = {n: i for i, n in enumerate(names)}
    surface = bind.Surface([garment], index, shaped=True)
    co = MIO.positions(me, np.float64)
    m = np.array(matrix, np.float64)
    rows, joints, weights = surface.weights_at(co @ m[:3, :3].T + m[:3, 3], len(names))
    kept = np.array([n in level.joints or n not in known for n in names])   # one no DNA names (an extra bone): kept
    rows, joints, weights = G.keep_joints(rows, joints, weights, G.kept_ancestors(_parents(arm), kept), len(names))
    if len(rows):
        rows, joints, weights = B.limit(rows, joints, weights, cap)
    return rows, joints, weights, names, len(co) - len(np.unique(rows))


def push(me, matrix, skin: _Skin, gap_mm: float, falloff_mm: float) -> tuple[int, int, int]:
    """Move the vertices of `me` (placed by `matrix`, at rest) under the skin above it by `gap_mm`, the cloth around
    with them. Returns (vertices under the skin before, moved, still under)."""
    co = MIO.positions(me, np.float64)
    if not len(co):
        return 0, 0, 0
    O = np.array(matrix, np.float64)
    world = co @ O[:3, :3].T + O[:3, 3]
    signed, amb, normals = skin.signed(world, normals=True)
    seed, frame, frozen, under = U.seeds(signed[None], amb[None], np.zeros(len(co), bool))
    if not seed.any():
        return int(under.sum()), 0, int(under.sum())
    shown = U.Shown(world, signed, amb, normals, lambda p: skin.signed(p, normals=True),
                    lambda ids: np.repeat(O[None, :3, :3], len(ids), axis=0), O)
    moves = U.solve(co, MIO.edges(me), [shown], seed, frame, frozen, gap_mm, falloff_mm / skin.mm, skin.mm)
    co = co + moves
    MIO.set_positions(me, co)
    me.update()
    after, amb2 = skin.signed(co @ O[:3, :3].T + O[:3, 3])
    return int(under.sum()), int(moves.any(1).sum()), int(((after < -U.UNDER_MM) & ~amb2).sum())


# ---------------------------------------------------------------- where the copies go

def _layer_collection(layer_coll, coll):
    if layer_coll.collection == coll:
        return layer_coll
    for child in layer_coll.children:
        found = _layer_collection(child, coll)
        if found is not None:
            return found
    return None


def lod_collection(context, arm, garment, lod: int) -> list:
    """The collections a garment's copy at `lod` goes to: the character's LOD collection (made under the character's
    collection, and hidden in the scene's view layers, when it has none), else the garment's own collections."""
    lods = [c for c in bpy.data.collections if PROP_COLLECTION_LOD in c
            and any(o.parent == arm and PROP_MESH_INDEX in o for o in c.objects)]
    same = [c for c in lods if int(c[PROP_COLLECTION_LOD]) == lod]
    if same:
        return [same[0]]
    root = next((p for c in lods for p in bpy.data.collections if p.children.get(c.name) == c), None)
    if root is None:
        return list(garment.users_collection) or [context.scene.collection]
    name = f"{root.name}_LOD{lod}"
    if root.children.get(name) is not None:          # made before: shown or hidden as the user left it
        return [root.children[name]]
    coll = ensure_collection(name, root)
    coll[PROP_COLLECTION_LOD] = lod
    for vl in context.scene.view_layers:             # as the assembler shows only its lowest LOD
        lc = _layer_collection(vl.layer_collection, coll)
        if lc is not None:
            lc.hide_viewport = True
    return [coll]


# ---------------------------------------------------------------- the plan

@dataclass
class Made:
    garment: object
    arm: object
    lod: int
    ratio: float
    mesh: object
    weights: tuple
    tris: int                        # its triangles (what Decimate counts)
    kept: int = 0
    under: int = 0
    moved: int = 0
    left: int = 0
    bare: int = 0
    object: object = None


def _refusal(obj) -> str:
    if source_of(obj) is not None or lod_record(obj) is not None:
        src = source_of(obj)
        return f"{obj.name} is a LOD of {src.name if src else 'a deleted garment'}: select the garment itself"
    if bind._is_character_mesh(obj):
        return f"{obj.name} is a mesh of a character"
    if obj.library or obj.data.library:
        return f"{obj.name} is linked from another file"
    if not len(obj.data.polygons):
        return f"{obj.name} has no faces"
    why = bind._unfit(obj)
    if why:
        return why
    if rig_of(obj) is None:
        return f"{obj.name} isn't bound to a character: bind it with Bind to Body first"
    return ""


def make_lods(context, garments, ratios, *, max_influences: int = 0, keep: bool = True, push_out: bool = True,
              gap_mm: float = 1.0, falloff_mm: float = 20.0) -> tuple[list, list[str]]:
    """Make LOD 1 to len(ratios) of each garment. Every copy is worked out before the scene changes; raises Refused,
    changing nothing. Returns (what was made, notes)."""
    if not ratios:
        raise Refused("Choose at least one level")
    for g in garments:
        why = _refusal(g)
        if why:
            raise Refused(why)
    bodies, notes, made, skins = {}, [], [], {}
    try:
        for g in garments:
            arm = rig_of(g)
            if arm not in bodies:
                bodies[arm] = body_of(arm)
                if len(ratios) > len(bodies[arm].levels):
                    n = len(bodies[arm].levels)
                    raise Refused(f"{arm.name}'s body has {n} lower level{'s' if n != 1 else ''} of detail (LOD 1 "
                                  f"to {n}): make at most {n}" if n else
                                  f"{arm.name}'s body has no lower levels of detail")
            body = bodies[arm]
            for level, ratio in zip(body.levels, ratios):
                me, kept = reduce(context, g, ratio, keep)
                m = Made(g, arm, level.lod, float(ratio), me, (), triangles(me), kept)
                made.append(m)
                cap = max_influences or level.cap
                rows, joints, weights, names, m.bare = weigh(g, me, g.matrix_world, arm, level, body.known, cap)
                m.weights = (rows, joints, weights, names)
                if push_out:
                    if (arm, level.lod) not in skins:
                        skins[(arm, level.lod)] = skin_at(context, arm, body, level)
                        if skins[(arm, level.lod)][2]:
                            notes.append(skins[(arm, level.lod)][2])
                    m.under, m.moved, m.left = push(me, g.matrix_world, skins[(arm, level.lod)][0], gap_mm, falloff_mm)
    except Exception:
        for m in made:
            bpy.data.meshes.remove(m.mesh)
        raise
    # the scene changes from here
    for g in garments:
        for old in copies_of(g):
            me = old.data
            bpy.data.objects.remove(old)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    for m in made:
        m.mesh.name = G.lod_name(m.garment.data.name, m.lod)
        obj = bpy.data.objects.new(G.lod_name(m.garment.name, m.lod), m.mesh)
        for c in lod_collection(context, m.arm, m.garment, m.lod):
            c.objects.link(obj)
        obj.matrix_world = m.garment.matrix_world.copy()
        keep = obj.vertex_groups.get(KEEP_GROUP)
        if keep is not None:
            obj.vertex_groups.remove(keep)
        rows, joints, weights, names = m.weights      # other groups (a hair group) come as Decimate leaves them
        bind._write_groups(obj, names, rows, joints, weights)
        bind._attach(obj, m.arm, m.arm.matrix_world.inverted())
        for slot, had in zip(obj.material_slots, m.garment.material_slots):
            if had.link == "OBJECT":                  # on the garment's object, so not on the mesh copied
                slot.link, slot.material = "OBJECT", had.material
        obj[PROP_LOD] = {"source": m.garment, "lod": m.lod, "ratio": m.ratio}
        packed = garment_atlas.record(m.garment)
        if packed is not None:
            obj[PROP_LOD]["uv_atlas"] = garment_atlas.uv_name(packed)
        m.object = obj
    for m in made:
        asked = m.ratio * triangles(m.garment.data)
        if m.kept and m.tris > 1.5 * asked + 8:
            notes.append(f"{m.object.name} keeps {m.tris} triangles for {asked:.0f} asked: its seams and borders "
                         "hold them (turn Keep Seams and Borders off to go lower)")
        if m.bare:
            notes.append(f"{m.object.name}: {m.bare} vertices without weight (the garment has none there)")
        if m.left:
            notes.append(f"{m.object.name}: {m.left} vertices still under the LOD {m.lod} body")
    return made, notes


# ---------------------------------------------------------------- the operator

def _selected(context) -> list:
    return [o for o in context.selected_objects if o.type == "MESH"]


class MFB_OT_make_garment_lods(bpy.types.Operator):
    """Make lower levels of detail of the selected bound garments: reduced copies with the garment's weights on the
    joints each level of the body keeps, pushed out above that level's body"""
    bl_idname = "mfb.make_garment_lods"
    bl_label = "Make Garment LODs"
    bl_options = {"REGISTER", "UNDO"}

    levels: IntProperty(name="Levels", default=3, min=1, max=MAX_LEVELS,
                        description="How many lower levels to make (LOD 1 to this), at most as many as the body has")
    ratios: FloatVectorProperty(name="Keep", size=MAX_LEVELS, min=0.005, max=1.0, subtype="NONE",
                                default=(0.5, 0.25, 0.12, 0.06, 0.03, 0.02, 0.01),
                                description="The share of the garment's faces each level keeps. Opening the tool sets "
                                            "them to what the body's own levels keep")
    keep_seams: BoolProperty(name="Keep Seams and Borders", default=True,
                             description="Keep the vertices on open borders, UV seams, marked seams and material edges "
                                         "where they are, so the UVs and the edges (a collar, a hem) hold")
    max_influences: IntProperty(name="Influences per Vertex", default=0, min=0, max=32,
                                description="Joints kept per vertex at every level, the largest weights first. 0: what "
                                            "each level of the body DNA allows")
    push_out: BoolProperty(name="Push Out", default=True,
                           description="Move the vertices that go under each level's body above it, by the gap")
    gap_mm: FloatProperty(name="Gap (mm)", default=1.0, min=0.1, max=20.0, soft_max=5.0,
                          description="How far above the level's body a vertex under it goes, at least")
    falloff_mm: FloatProperty(name="Falloff (mm)", default=20.0, min=0.0, max=500.0, soft_max=100.0,
                              description="How far around the vertices under the body the cloth moves with them")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = next((a for a in (rig_of(o) for o in _selected(context)) if a is not None), None)
        if arm is not None:
            try:
                levels = body_of(arm).levels
            except Refused:
                levels = []
            if levels:
                self.levels = len(levels)
                self.ratios = [lv.ratio for lv in levels] + list(self.ratios)[len(levels):]
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "levels")
        col = layout.column(align=True)
        for i in range(self.levels):
            col.prop(self, "ratios", index=i, text=f"LOD {i + 1} Keeps")
        layout.prop(self, "keep_seams")
        layout.prop(self, "max_influences")
        layout.prop(self, "push_out")
        col = layout.column(align=True)
        col.active = self.push_out
        col.prop(self, "gap_mm")
        col.prop(self, "falloff_mm")

    def execute(self, context):
        garments = [o for o in _selected(context) if source_of(o) is None and lod_record(o) is None
                    and not bind._is_character_mesh(o)]
        if not garments:
            self.report({"ERROR"}, "Select the bound garments to make LODs of (not their LODs, nor the character's "
                                   "own meshes)")
            return {"CANCELLED"}
        context.window_manager.progress_begin(0, 1)
        try:
            made, notes = make_lods(context, garments, list(self.ratios)[:self.levels],
                                    max_influences=self.max_influences, keep=self.keep_seams,
                                    push_out=self.push_out, gap_mm=self.gap_mm, falloff_mm=self.falloff_mm)
        except Refused as exc:
            self.report({"ERROR"}, f"{exc}. Nothing was changed")
            return {"CANCELLED"}
        finally:
            context.window_manager.progress_end()
        per = {}
        for m in made:
            per.setdefault(m.lod, []).append(m.tris)
        detail = ", ".join(f"LOD {lod} {sum(f)} triangles" for lod, f in sorted(per.items()))
        moved = sum(m.moved for m in made)
        msg = (f"Made {len(made)} LOD{'s' if len(made) != 1 else ''} of {len(garments)} garment"
               f"{'s' if len(garments) != 1 else ''} ({detail})"
               + (f"; pushed {moved} vertices above the lower bodies" if self.push_out else ""))
        self.report({"WARNING"} if notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


def draw_panel(layout, context) -> None:
    """Make Garment LODs, in the Bind to Body panel."""
    row = layout.row()
    row.enabled = any(rig_of(o) is not None and source_of(o) is None and lod_record(o) is None
                      for o in _selected(context))
    row.operator(MFB_OT_make_garment_lods.bl_idname, icon="MOD_DECIM")


CLASSES = (MFB_OT_make_garment_lods,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

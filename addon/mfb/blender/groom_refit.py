"""Refit Groom (Groom Exporter): keep hair on the skin it grows from when the head or the body changes shape, or move
it onto another MetaHuman.

Each selected hair (a Curves object) is read as it is stored: its points, not its modifiers. Its strands go from the
skin they were made on (From) to the character's skin now (To), by core.groom_refit: each root keeps its place on the
skin (by its surface UV, or its nearest point), each strand turns with the skin around its root near the root and with
the whole skin further along, and points that end up under To's skin are lifted out.

The skin is the character's LOD 0 head mesh, or its LOD 0 body mesh for body hair (Skin: Auto takes the mesh the hair
grows on, its Surface, else the head), at rest (its Basis), in its rig's space and units. From is either
- a DNA file: the head (or body) as it was before Neutral From Mesh, Any Topology, Apply Neutral or Body Shape changed
  it, by default the DNA the hair was last refit to (recorded on it), else the DNA the character was assembled from.
  Its mesh is read where the character's rig puts it, and must have the faces of To's mesh on the same vertices;
- another character in the scene, whose LOD 0 mesh of the same role must have the same faces on the same vertices.
  The hair's place, its parent and its Surface go from From's rig and mesh to To's, and its widths into To's units
  (a rig assembled in metres or in centimetres).
The refit hair replaces the hair (Result: Replace) or comes as a copy (Copy). Everything is checked and worked out
before anything changes, so a refusal changes nothing.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, StringProperty
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import meshio as MIO
from ..core import groom_refit as G
from ..core import penetration as P
from ..core import refit as CR
from ..dna.reader import read_dna
from . import penetration, pose_ui, refit, rig
from .build import PROP_DNA_PATH, PROP_MESH_INDEX, PROP_ROLE, same_corners
from .fit_report import not_shown

PROP_FIT_DNA = "mfb_groom_dna"   # on a hair: the DNA file of the skin it was last refit to, From's default next time
ROOT_MM = 5.0         # a root further than this from From's skin doesn't grow from it: its strand moves with the whole
FAR_MM = 20.0         # hair whose roots are further than this from From's skin, as a median, gets a note
UV_SLACK_MM = 1.0     # a root's UV place counts when it is no further from the root than its nearest point and this
PATCH_MM = 10.0       # the skin around a root that turns its strand near the root
FOLLOW_MM = 30.0      # along this much of a strand, it changes from turning with its root's skin to the whole skin's
GAP_MM = 0.2          # points lifted out of the skin end this far above it
SEARCH_MM = 50.0      # a point further than this from To's skin isn't under it


class Refused(Exception):
    """Why the hair can't be refit; nothing is changed."""


def _some(names, most: int = 3) -> str:
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# ---------------------------------------------------------------- the characters

def character_rigs(scene) -> list:
    """The armatures of `scene` that hold an assembled head or body mesh, by name."""
    return sorted((o for o in scene.objects if o.type == "ARMATURE" and any(
        c.type == "MESH" and c.get(PROP_ROLE) in ("head", "body") and PROP_MESH_INDEX in c
        and rig.PROP_PREVIEW_MESH not in c for c in o.children)), key=lambda o: o.name)


def skin_mesh(context, arm, role: str):
    """The character's LOD 0 mesh of `role` ("head" or "body"); Refused without one."""
    owners = penetration._head_rigs(context, arm) if role == "head" else [arm]
    mesh, why = penetration._lod0(owners, role)
    if mesh is None:
        raise Refused(why or f"{arm.name} holds no LOD 0 {role} mesh ({role}_lod0_mesh): pick the character's rig "
                             f"that holds it, or set Skin to the {'body' if role == 'head' else 'head'}")
    return mesh


def _surface_role(hair) -> str | None:
    """The role of the character mesh the hair grows on (its Surface), or None."""
    surface = hair.data.surface
    role = surface.get(PROP_ROLE) if surface is not None else None
    return role if role in ("head", "body") else None


def role_of(hair, skin: str) -> str:
    """The skin a hair is refit on: `skin` ("HEAD", "BODY"), or with "AUTO", its Surface's, else the head."""
    if skin != "AUTO":
        return skin.lower()
    return _surface_role(hair) or "head"


def owner_rig(hair, rigs):
    """The character whose mesh the hair grows on (its Surface's rig, or for a split head rig, that rig), or None."""
    surface = hair.data.surface
    if surface is None or _surface_role(hair) is None:
        return None
    return surface.parent if surface.parent in rigs else None


def current_dna(mesh) -> str:
    """The DNA file a character mesh's rig uses now (its working copy after an edit), else the one it was built
    from."""
    owner, role = mesh.parent, mesh.get(PROP_ROLE)
    kind_prop = pose_ui.KIND_PROP.get(role)
    return str((owner.get(kind_prop) if owner is not None and kind_prop else "") or mesh.get(PROP_DNA_PATH, ""))


def original_dna(mesh) -> str:
    """The DNA file a character mesh was assembled from, before any edit."""
    owner, role = mesh.parent, mesh.get(PROP_ROLE)
    first = owner.get(pose_ui.ORIGINAL_PROP.format(kind=role)) if owner is not None else None
    return str(first or mesh.get(PROP_DNA_PATH, ""))


def default_dna(hair, mesh) -> str:
    """From's DNA file by default: the one the hair was last refit to, when it is there, else the one the character
    was assembled from."""
    last = hair.get(PROP_FIT_DNA)
    if isinstance(last, str) and last and Path(bpy.path.abspath(last)).is_file():
        return last
    return original_dna(mesh)


class Side:
    """A skin at rest: its points (V, 3) in its rig's space and units, the rig, its units per metre, and what it is
    called in messages. `mesh` is the character's mesh (None for a DNA file's)."""

    def __init__(self, points, arm, per_metre: float, label: str, mesh=None):
        self.points, self.arm, self.per_metre, self.label, self.mesh = points, arm, per_metre, label, mesh


def character_side(context, arm, role: str) -> Side:
    mesh = skin_mesh(context, arm, role)
    return Side(refit._Skin.rest(mesh), mesh.parent, refit.units_per_metre(mesh.parent), arm.name, mesh)


def dna_side(path: str, to_mesh) -> Side:
    """To's mesh as the DNA file `path` has it, where To's rig puts its mesh. Refused for a file that can't be read,
    or whose mesh doesn't have To's mesh's faces on the same vertices."""
    if not path:
        raise Refused("Pick the DNA file of the skin as it was (From)")
    full = bpy.path.abspath(path)
    name = Path(full).name
    if not Path(full).is_file():
        raise Refused(f"{name} isn't there ({full}): pick the DNA file of the skin as it was")
    mi = int(to_mesh[PROP_MESH_INDEX])
    try:
        dna = read_dna(full, blend_shapes=False, meshes={mi})
    except Exception as e:
        raise Refused(f"{name} can't be read as a DNA file ({e})") from None
    src = dna.meshes[mi] if mi < len(dna.meshes) else None
    if src is None:
        raise Refused(f"{name} has no mesh {mi} ({to_mesh.data.name}'s): pick the DNA file of this "
                      f"{to_mesh.get(PROP_ROLE)}")
    if len(src.positions) != len(to_mesh.data.vertices) or not same_corners(to_mesh.data, src):
        raise Refused(f"{name}'s mesh {mi} doesn't have the faces of {to_mesh.name} on the same vertices "
                      f"({len(src.positions)} vertices, {len(to_mesh.data.vertices)} on {to_mesh.name}): pick the DNA "
                      "file of this character's skin as it was")
    arm = to_mesh.parent
    space = rig.character_space(arm, dna)
    m = refit._rig_matrix(to_mesh, arm)
    return Side(refit._apply(m, space.points(src.positions)), arm, refit.units_per_metre(arm), name)


# ---------------------------------------------------------------- the skins, joined

class Pair:
    """From's skin and To's, vertex by vertex, in From's units: the triangles and UVs (of To's mesh, both skins have
    its faces), how the skin turned around each vertex and as a whole, and the trees to find the nearest point of
    each. The trees hold float32 positions: they are made around the middle of the skin."""

    def __init__(self, src: Side, dst: Side, uv_map: str = ""):
        me = dst.mesh.data
        me.calc_loop_triangles()
        self.tris = MIO.triangles(me)
        if not len(self.tris):
            raise Refused(f"{dst.mesh.name} has no faces")
        uv = me.uv_layers.get(uv_map) if uv_map else None
        uv = uv or me.uv_layers.active
        loops = MIO.read(me.loop_triangles, "loops", 3, np.int64)
        self.tri_uv = MIO.read(uv.data, "uv", 2, np.float64)[loops] if uv is not None else None
        self.scale = dst.per_metre / src.per_metre                # To's units per From's
        self.mm = 1000.0 / src.per_metre                           # mm per unit of From's
        self.src, self.dst = np.asarray(src.points, np.float64), np.asarray(dst.points, np.float64) / self.scale
        edges = MIO.edges(me)
        lengths = np.linalg.norm(self.src[edges[:, 1]] - self.src[edges[:, 0]], axis=1) * self.mm
        lengths = lengths[lengths > 0.0]
        time = max(CR.time_for(PATCH_MM, float(np.median(lengths)) if len(lengths) else 0.0), 1.0)
        self.patches = G.covariances(self.src, self.dst, edges, time)
        self.whole = G.kabsch(G.whole(self.src, self.dst))[0]
        self.middle = (self.src.min(axis=0) + self.src.max(axis=0)) / 2.0
        self._trees, self._skins = {}, {}

    def tree(self, which: str) -> BVHTree:
        if which not in self._trees:
            pts = self.src if which == "src" else self.dst
            self._trees[which] = BVHTree.FromPolygons((pts - self.middle).tolist(), self.tris.tolist(),
                                                      all_triangles=True)
        return self._trees[which]

    def skin(self, which: str) -> P.Skin:
        if which not in self._skins:
            pts = self.src if which == "src" else self.dst
            self._skins[which] = P.Skin(pts, self.tris, np.zeros(len(pts), np.int64), P.WELD_MM / self.mm)
        return self._skins[which]

    def nearest(self, points, which: str = "src", limit: float | None = None):
        """(found (N,) bools, places (N, 3), triangles (N,)): each point's nearest point of a skin, within `limit`
        (From's units) if given."""
        n = len(points)
        found, loc, tri = np.zeros(n, bool), np.zeros((n, 3)), np.zeros(n, np.int64)
        find, middle = self.tree(which).find_nearest, self.middle
        for i, p in enumerate((np.asarray(points, np.float64) - middle).tolist()):
            hit = find(p, limit) if limit is not None else find(p)
            if hit[0] is not None:
                found[i], loc[i], tri[i] = True, hit[0], hit[2]
        loc += middle
        return found, loc, tri

    def signed(self, points, which: str, limit: float):
        """(found, signed_mm, ambiguous, normals) of points within `limit` of a skin (core.penetration)."""
        found, loc, tri = self.nearest(points, which, limit)
        signed, amb, normals = np.full(len(points), np.inf), np.zeros(len(points), bool), np.zeros((len(points), 3))
        if found.any():
            s, a, n = self.skin(which).classify(np.asarray(points)[found], loc[found], tri[found], self.mm,
                                                normals=True)
            signed[found], amb[found], normals[found] = s, a, n
        return found, signed, amb, normals


# ---------------------------------------------------------------- the hair

def _hair_points(curves) -> tuple[np.ndarray, np.ndarray]:
    """(sizes (C,), positions (P, 3) in the hair object's space) of a Curves data block, as stored."""
    offsets = np.zeros(len(curves.curves) + 1, np.int64)
    if len(curves.curves):
        tmp = np.zeros(len(offsets), np.int32)
        curves.curve_offset_data.foreach_get("value", tmp)
        offsets = tmp.astype(np.int64)
    pos = np.zeros(len(curves.points) * 3, np.float32)
    curves.position_data.foreach_get("vector", pos)
    return np.diff(offsets), pos.reshape(-1, 3).astype(np.float64)


def _root_uvs(curves) -> np.ndarray | None:
    """(C, 2) the strands' surface UVs (`surface_uv_coordinate`), or None when the hair has none set."""
    a = curves.attributes.get("surface_uv_coordinate")
    if a is None or a.domain != "CURVE" or a.data_type != "FLOAT2" or not len(curves.curves):
        return None
    uv = np.zeros(len(a.data) * 2, np.float32)
    a.data.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    return uv if np.any(uv != 0.0) else None


def check_hair(context, hair, replace: bool) -> None:
    """Refuse hair that can't be refit as it is."""
    why = not_shown(context, hair)
    if why:
        raise Refused(why)
    if replace and (hair.library or hair.data.library):
        raise Refused(f"{hair.name} is linked from another file: make it local, or refit it as a copy")
    if hair.parent is not None and hair.parent_type != "OBJECT":
        raise Refused(f"{hair.name} is parented to {hair.parent.name} by {hair.parent_type.title()}, which a pose "
                      "moves: parent it as an object")
    if abs(np.linalg.det(np.array(hair.matrix_world)[:3, :3])) < 1e-12:
        raise Refused(f"{hair.name} has a scale of zero: fix its transform first")


class Planned:
    """One hair worked out: its new points in its (new) object space, its place in To's rig space, and what was
    done, for the report."""

    def __init__(self, hair, src: Side, pair: Pair, follow_mm: float, gap_mm: float):
        self.hair, self.notes = hair, []
        c = hair.data
        sizes, local = _hair_points(c)
        t = refit._rig_matrix(hair, src.arm)                        # the hair in From's rig space
        self.placed = t.copy()                                      # ... and in To's, in To's units
        self.placed[:3, 3] *= pair.scale
        pts = refit._apply(t, local)
        self.strands, self.lifted, self.loose, self.left_under = len(sizes), 0, 0, 0
        self.moved_mm = 0.0
        if not len(sizes):
            self.points = local.copy()
            self.notes.append(f"{hair.name} has no strands")
            return
        first = G.starts(sizes)
        roots = pts[first]
        _, _, near_tri = pair.nearest(roots)
        uv = _root_uvs(c)
        tri, bary, gap, _ = G.bind_roots(roots, pair.tris, pair.src, near_tri, uv,
                                             pair.tri_uv if uv is not None else None, UV_SLACK_MM / pair.mm)
        loose = gap * pair.mm > ROOT_MM
        far = float(np.median(gap)) * pair.mm
        if far > FAR_MM:
            self.notes.append(f"{hair.name}'s roots are {far:.0f} mm from {src.label}'s skin (the median): check that "
                              f"it was made on {src.label}")
        foot_old = G.feet(pair.tris, pair.src, tri, bary)
        foot_new = G.feet(pair.tris, pair.dst, tri, bary)
        near = G.kabsch(G.at(pair.patches, pair.tris, tri, bary))
        near[loose] = pair.whole
        whole = np.broadcast_to(pair.whole, near.shape)
        new = G.move(pts, sizes, foot_old, foot_new, near, whole, follow_mm / pair.mm)

        # points that end up under To's skin, that were outside From's, are lifted out
        root = np.zeros(len(pts), bool)
        root[first] = True
        found, signed, amb, normals = pair.signed(new, "dst", SEARCH_MM / pair.mm)
        under = found & ~root & ~amb & (signed < -P.UNDER_MM)
        depth = np.zeros(len(pts))
        if under.any():
            at = np.flatnonzero(under)
            was_found, was, was_amb, _ = pair.signed(pts[at], "src", SEARCH_MM / pair.mm)
            before = was_found & ~was_amb & (was < -P.UNDER_MM)     # under From's skin already: left as it was
            self.left_under = int(before.sum())
            at = at[~before]
            depth[at] = (gap_mm - signed[at]) / pair.mm
            self.lifted = len(at)
        if self.lifted:
            new = new + G.lift(sizes, depth, normals)
        self.loose = int(loose.sum())
        self.moved_mm = float(np.linalg.norm(foot_new - foot_old, axis=1).max()) * pair.mm
        self.points = refit._apply(np.linalg.inv(self.placed), new * pair.scale)


def _retarget(obj, src: Side, dst: Side):
    """The object of To's that stands for `obj`, one of From's (its mesh or its rig), or None."""
    if src.mesh is not None and obj == src.mesh:
        return dst.mesh
    if obj == src.arm:
        return dst.arm
    return None


def _write(context, target, plan: Planned, src: Side, dst: Side, scale: float) -> None:
    """Give `target` (the hair or its copy) the plan's points, and between characters its new place, parent, Surface
    and widths in To's units, and what the hair tools keep on it for To (Attach Hair, Grow Hair, Eyelash Maker)."""
    from ..groom import attach, eyelash, grow
    copied = target != plan.hair
    c = target.data
    c.position_data.foreach_set("vector", plan.points.astype(np.float32).ravel())
    if scale != 1.0:
        radius = c.attributes.get("radius")
        if radius is not None and radius.domain == "POINT" and radius.data_type == "FLOAT":
            r = np.zeros(len(radius.data), np.float32)
            radius.data.foreach_get("value", r)
            radius.data.foreach_set("value", r * scale)
    if src.mesh is not None:                                    # another character's: the hair goes to To
        if c.surface is not None and (new := _retarget(c.surface, src, dst)) is not None:
            c.surface = new
        world = dst.arm.matrix_world @ _matrix(plan.placed)
        if target.parent is not None and (new := _retarget(target.parent, src, dst)) is not None:
            target.parent = new
            target.matrix_parent_inverse = new.matrix_world.inverted()
        target.matrix_world = world
    if src.mesh is not None or copied:
        eyelash.moved(target, src.arm, dst.arm, copied)
        grow.moved(context, target, dst.mesh)
    if src.mesh is not None:
        attach.moved(target, src.mesh, src.arm, dst.mesh, dst.arm)
    path = current_dna(dst.mesh)
    if path:
        target[PROP_FIT_DNA] = path
    c.update_tag()


def _matrix(m):
    return Matrix(np.asarray(m).tolist())


def refit_grooms(context, hairs, *, source_kind: str, source: str = "", source_dna: str = "", target: str = "",
                 skin: str = "AUTO", replace: bool = True, follow_mm: float = FOLLOW_MM, gap_mm: float = GAP_MM,
                 progress=None) -> tuple[list, list[Planned], list[str], str]:
    """Refit `hairs` from From (`source_kind` "DNA": the DNA file `source_dna`; "CHARACTER": the rig named `source`)
    to the rig named `target`. Returns (the hair objects refit, their plans, notes, From's name). Raises Refused,
    changing nothing. `progress` is called with the share of the hair worked out, 0 to 1."""
    if not hairs:
        raise Refused("Select the hair (Curves objects) to refit")
    rigs = character_rigs(context.scene)
    dst_arm = next((a for a in rigs if a.name == target), None)
    if dst_arm is None:
        raise Refused(f"{target} is not a rig with an assembled head or body in this scene" if target
                      else "Pick the character to fit the hair to (To)")
    src_arm = None
    if source_kind == "CHARACTER":
        src_arm = next((a for a in rigs if a.name == source), None)
        if src_arm is None:
            raise Refused(f"{source} is not a rig with an assembled head or body in this scene" if source
                          else "Pick the character the hair was made on (From)")
        if src_arm == dst_arm:
            raise Refused(f"From and To are both {dst_arm.name}: to follow a change of its skin, set From to the DNA "
                          "file it had before")
    for arm in dict.fromkeys(a for a in (src_arm, dst_arm) if a is not None):
        why = not_shown(context, arm)
        if why:
            raise Refused(why)
    for hair in hairs:
        check_hair(context, hair, replace)
    shared = [h.name for h in hairs if any(o is not h and o.data == h.data for o in hairs)]
    if replace and shared:
        raise Refused(f"{_some(shared)} share their hair data: select one of them, or refit them as copies")

    pairs, plans, notes, src_label = {}, [], [], ""
    for i, hair in enumerate(hairs):
        role = role_of(hair, skin)
        key = (role, hair.data.surface_uv_map)
        if key not in pairs:
            to_mesh = skin_mesh(context, dst_arm, role)
            dst = Side(refit._Skin.rest(to_mesh), to_mesh.parent, refit.units_per_metre(to_mesh.parent),
                       dst_arm.name, to_mesh)
            if src_arm is not None:
                src = character_side(context, src_arm, role)
                if not refit._same_faces(src.mesh.data, to_mesh.data):
                    a, b = src.mesh, to_mesh
                    raise Refused(f"The LOD 0 {role} meshes {a.name} ({src_arm.name}, {len(a.data.vertices)} vertices) "
                                  f"and {b.name} ({dst_arm.name}, {len(b.data.vertices)} vertices) don't have the same "
                                  f"faces on the same vertices: hair can be refit only between two {role}s of the same "
                                  "topology")
            else:
                src = dna_side(source_dna, to_mesh)
            pairs[key] = (src, dst, Pair(src, dst, hair.data.surface_uv_map))
        src, dst, pair = pairs[key]
        src_label = src.label
        plan = Planned(hair, src, pair, follow_mm, gap_mm)
        plans.append((plan, src, dst, pair))
        notes += plan.notes
        if progress is not None:
            progress((i + 1) / len(hairs))

    def depth(obj) -> int:
        return 1 + depth(obj.parent) if obj.parent is not None else 0

    made, done = [], []
    try:
        # guides after the hair they are parented to: each takes its place in the world, and a parent that moves later
        # would take it along
        for plan, src, dst, pair in sorted(plans, key=lambda p: depth(p[0].hair)):
            target_obj = plan.hair
            if not replace:
                hair = plan.hair
                target_obj = hair.copy()
                made.append(target_obj)
                target_obj.data = hair.data.copy()
                suffix = refit._name_for(dst.arm) if src.mesh is not None else "refit"
                target_obj.name = target_obj.data.name = f"{hair.name}_{suffix}"
                for coll in hair.users_collection:
                    coll.objects.link(target_obj)
            _write(context, target_obj, plan, src, dst, pair.scale)
            done.append((plan.hair, target_obj))
    except BaseException:
        for obj in made:                                        # nothing is left made
            data = obj.data
            bpy.data.objects.remove(obj)
            if data is not None and not data.users:
                bpy.data.hair_curves.remove(data)
        raise
    if not replace:
        from ..groom import guides, ui as gui
        notes += guides.relink(context, dict(done))
        for hair, copy in done:
            gui.list_copy(context, hair, copy)
    order = {hair: i for i, hair in enumerate(hairs)}
    done.sort(key=lambda d: order[d[0]])
    return [d[1] for d in done], [p[0] for p in plans], notes, src_label


# ---------------------------------------------------------------- the operator

def _rig_names(self, context, edit_text):
    return [a.name for a in character_rigs(context.scene)]


def _hairs(context) -> list:
    return [o for o in context.selected_objects if o.type == "CURVES"]


class MFB_OT_refit_groom(bpy.types.Operator):
    """Move the selected hair with the skin it grows from: after the head or the body changed shape (From: the DNA
    it had), or onto another character (From: that character). Roots keep their place on the skin, strands turn with
    it, and strands that end up under the skin are lifted out"""
    bl_idname = "mfb.refit_groom"
    bl_label = "Refit Groom"
    bl_options = {"REGISTER", "UNDO"}

    source_kind: EnumProperty(
        name="From", default="DNA",
        items=(("DNA", "Skin As It Was", "The character's skin as a DNA file had it: the DNA from before Neutral From "
                                         "Mesh, Any Topology, Apply Neutral or Body Shape changed it"),
               ("CHARACTER", "Another Character", "The hair was made on another character in this scene, of the same "
                                                  "topology")))
    source_dna: StringProperty(
        name="DNA File", subtype="FILE_PATH", options={"SKIP_SAVE"},
        description="The DNA of the skin the hair was made on. By default the one the hair was last refit to, else "
                    "the one the character was assembled from")
    source: StringProperty(name="Character", options={"SKIP_SAVE"}, search=_rig_names,
                           description="The character the hair was made on")
    target: StringProperty(name="To", options={"SKIP_SAVE"}, search=_rig_names,
                           description="The character to fit the hair to (by default, the one it grows on)")
    skin: EnumProperty(
        name="Skin", default="AUTO",
        items=(("AUTO", "Auto", "The mesh the hair grows on (its Surface), else the head"),
               ("HEAD", "Head", "The character's LOD 0 head mesh"),
               ("BODY", "Body", "The character's LOD 0 body mesh")))
    result: EnumProperty(
        name="Result", default="REPLACE",
        items=(("REPLACE", "Replace", "The hair itself is refit"),
               ("COPY", "Copy", "A refit copy of the hair is made next to it, to compare")))
    follow_mm: FloatProperty(
        name="Follow Skin For (mm)", default=FOLLOW_MM, min=0.0, soft_max=200.0,
        description="Along this much of each strand, from its root, the strand changes from turning with the skin "
                    "around its root to turning with the whole head: long hair moves as one piece")
    gap_mm: FloatProperty(
        name="Lift Gap (mm)", default=GAP_MM, min=0.0, soft_max=5.0,
        description="Strands that end up under the skin are lifted out to this far above it")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        hairs = _hairs(context)
        rigs = character_rigs(context.scene)
        owners = {owner_rig(h, rigs) for h in hairs} - {None}
        owner = next(iter(owners)) if len(owners) == 1 else None
        if not self.target:                              # the rig picked last (active), else the one it grows on
            active = context.active_object
            dst = active if active in rigs else (owner or (rigs[0] if len(rigs) == 1 else None))
            self.target = dst.name if dst else ""
        dst = next((a for a in rigs if a.name == self.target), None)
        if owner is not None and dst is not None and owner != dst:
            self.source_kind, self.source = "CHARACTER", owner.name
        if not self.source_dna and hairs and dst is not None:
            try:
                self.source_dna = bpy.path.abspath(default_dna(hairs[0], skin_mesh(context, dst,
                                                                                   role_of(hairs[0], self.skin))))
            except Refused:
                pass
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "source_kind")
        if self.source_kind == "DNA":
            layout.prop(self, "source_dna")
        else:
            layout.prop(self, "source", icon="ARMATURE_DATA")
        layout.prop(self, "target", icon="ARMATURE_DATA")
        layout.prop(self, "skin")
        layout.prop(self, "result", expand=True)
        col = layout.column(align=True)
        col.prop(self, "follow_mm")
        col.prop(self, "gap_mm")

    def execute(self, context):
        hairs = _hairs(context)
        wm = context.window_manager
        wm.progress_begin(0.0, 1.0)
        try:
            done, plans, notes, src_label = refit_grooms(
                context, hairs, source_kind=self.source_kind, source=self.source, source_dna=self.source_dna,
                target=self.target, skin=self.skin, replace=self.result == "REPLACE", follow_mm=self.follow_mm,
                gap_mm=self.gap_mm, progress=wm.progress_update)
        except Refused as e:
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        if self.result == "COPY":
            for o in context.selected_objects:
                o.select_set(False)
            for o in done:
                try:
                    o.select_set(True)
                except RuntimeError:                     # not in this view layer
                    pass
            context.view_layer.objects.active = done[0]
        strands = sum(p.strands for p in plans)
        msg = [f"Refit {len(done)} hair object{'s' if len(done) > 1 else ''} ({strands} strands) from {src_label} to "
               f"{self.target}" + (" as copies" if self.result == "COPY" else ""),
               f"roots moved up to {max(p.moved_mm for p in plans):.1f} mm"]
        lifted = sum(p.lifted for p in plans)
        if lifted:
            msg.append(f"{lifted} points lifted out of the skin")
        loose = sum(p.loose for p in plans)
        if loose:
            notes.append(f"{loose} {'strand has its root' if loose == 1 else 'strands have their roots'} over "
                         f"{ROOT_MM:.0f} mm from the skin: {'it' if loose == 1 else 'they'} moved with the whole skin")
        under = sum(p.left_under for p in plans)
        if under:
            notes.append(f"{under} points were under the skin before: they were left there")
        self.report({"WARNING"} if notes else {"INFO"}, "; ".join(msg + notes))
        return {"FINISHED"}


CLASSES = (MFB_OT_refit_groom,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

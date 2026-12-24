"""Bind to Body: skin the selected meshes (clothes, hair, accessories) to an assembled character's rig.

Each vertex takes the skin weights of the nearest point on the character's body mesh (and, if asked, on its
head mesh), blended over the triangle that point lies in. Vertices marked as hair can then be handed over to
the `head` joint along the neck, the weights are cut to a number of influences per vertex and normalized, and
the meshes are parented to the rig with an Armature modifier. The character's own meshes are never changed;
the body can be hidden under the clothes, and stays in the rig.

Every selected mesh is checked and weighted before any is changed, so a refusal leaves them all as they were.
Bound meshes carry `rig.PROP_BOUND`: the face rig leaves their shape keys alone. Small pieces can take their weights
from a garment instead (garment.py); Bind to Body removes that link. Refit to Character (refit.py) binds the copies it
makes with `bind_meshes`, as the operator does.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import meshio as MIO
from ..core import bind as B
from ..dna.reader import read_dna
from . import rig
from .build import PROP_DNA_PATH, PROP_MESH_INDEX, PROP_ROLE
from .ctx import window_override

DEFAULT_INFLUENCES = 8          # when the body DNA gives no limit (the same default as Apply Skin Weights)
NECK_JOINT, HEAD_JOINT = "neck_01", "head"
# On a piece bound with Bind to Garment (garment.py): {"garment": the object whose weights it took, "same_per_part",
# "influences": the options used}
PROP_GARMENT = "mfb_garment"


class Refused(Exception):
    """Why the meshes can't be bound; nothing is changed."""


def _is_character_mesh(obj) -> bool:
    """A mesh built from a DNA (by the Character Assembler) or for the game LOD preview."""
    return PROP_ROLE in obj or PROP_MESH_INDEX in obj or rig.PROP_PREVIEW_MESH in obj


def character_mesh(arm, role: str):
    """The skin mesh of `role` ("body" or "head") that the Character Assembler skinned to `arm`, at the lowest LOD
    built: `<role>_lod<n>_mesh`, never the teeth or eyes of the head. A body DNA holds only body meshes, so
    without one of that name the largest body mesh does."""
    found = [o for o in arm.children if o.type == "MESH" and o.get(PROP_ROLE) == role and PROP_MESH_INDEX in o
             and rig.PROP_PREVIEW_MESH not in o]
    for lod in range(8):
        named = [o for o in found if o.data.name.split(".")[0] == f"{role}_lod{lod}_mesh"]
        if named:
            return named[0]
    return max(found, key=lambda o: len(o.data.vertices), default=None) if role == "body" else None


def body_rigs(scene) -> list:
    """Armatures of `scene` holding an assembled body mesh, by name."""
    return sorted((o for o in scene.objects if o.type == "ARMATURE" and character_mesh(o, "body")),
                  key=lambda o: o.name)


def _pick_rig(context, name: str):
    """The rig named `name` in this scene; else the active object if it is one; else the scene's only one."""
    rigs = body_rigs(context.scene)
    if name:
        return next((a for a in rigs if a.name == name), None)
    active = context.active_object
    if active in rigs:
        return active
    return rigs[0] if len(rigs) == 1 else None


def _left_out(obj) -> str:
    """Why the mesh `obj` is never bound, or "" when it can be."""
    if _is_character_mesh(obj):
        return f"{obj.name} is a mesh of a character"
    if obj.library or obj.data.library:
        return f"{obj.name} is linked from another file"
    if not len(obj.data.vertices):
        return f"{obj.name} has no vertices"
    return ""


def _targets(objects) -> tuple[list, list[str]]:
    """The meshes of `objects` to bind, and why others were left out."""
    meshes = [(obj, _left_out(obj)) for obj in objects if obj.type == "MESH"]
    return [obj for obj, why in meshes if not why], [why for _, why in meshes if why]


def _on_a_joint(obj) -> str:
    """Why Bind to Body leaves this mesh alone: a ring Ring Fit fitted, or nails of Make Nails, are weighted to one
    joint each, and would bend with the skin's weights. "" for any other mesh."""
    from . import nail_maker, rings
    if rings._link(obj) is not None:
        return f"{obj.name} was left as it is: Ring Fit put it on its finger, and Refit there fits it again"
    if nail_maker.PROP in obj:
        return f"{obj.name} were left as they are: Make Nails makes them again for a changed body"
    return ""


def _key_points(kb) -> np.ndarray:
    return MIO.key_positions(kb, np.float64)


def _shaped_points(obj, correctives: bool = False) -> np.ndarray:
    """The mesh's vertices as its shape keys put them (a garment fitted with a key is bound where the key puts
    it), without its modifiers: relative keys mixed by value and vertex group, or the one key shown alone.
    Absolute keys are refused before (`_refusal`). The clothing correctives, which the body rig plays in a pose, count
    only with `correctives`: the result is the garment at rest."""
    me = obj.data
    keys = me.shape_keys
    if keys is None or not len(keys.key_blocks):
        return MIO.positions(me, np.float64)
    ref = keys.reference_key
    posed = () if correctives else tuple(obj.get(rig.PROP_CORRECTIVES) or ())
    if obj.show_only_shape_key:
        alone = obj.active_shape_key
        return _key_points(ref if alone is None or alone.name in posed else alone)
    co = _key_points(ref)
    for kb in keys.key_blocks:
        if kb == ref or kb.mute or kb.value == 0.0 or kb.name in posed:
            continue
        delta = _key_points(kb) - _key_points(kb.relative_key)
        mask = _group_mask(obj, kb.vertex_group) if kb.vertex_group else None
        co += kb.value * (delta if mask is None else delta * mask[:, None])
    return co


def _world_points(obj, shaped: bool = False) -> np.ndarray:
    if shaped:
        co = _shaped_points(obj)
    else:
        co = MIO.positions(obj.data, np.float64)
    m = np.array(obj.matrix_world, np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def _source_weights(obj, joint_index: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """(V, K) joints and weights of each vertex of `obj`, from its vertex groups named after a joint (weight 0
    in unused slots)."""
    to_joint = {g.index: joint_index.get(g.name, -1) for g in obj.vertex_groups}
    entries = [[(to_joint[g.group], g.weight) for g in v.groups if to_joint.get(g.group, -1) >= 0 and g.weight > 0]
               for v in obj.data.vertices]
    k = max(1, max((len(e) for e in entries), default=1))
    joints = np.zeros((len(entries), k), np.int64)
    weights = np.zeros((len(entries), k), np.float64)
    for i, e in enumerate(entries):
        if e:
            joints[i, :len(e)], weights[i, :len(e)] = zip(*e)
    return joints, weights


def _triangles(obj, points: np.ndarray | None = None) -> np.ndarray:
    """(T, 3) the vertices of the mesh's triangles. `points`: the local positions to cut its faces at, when they
    aren't the mesh's own: which diagonal splits a quad depends on its shape."""
    me = obj.data if points is None else obj.data.copy()
    try:
        if points is not None:
            MIO.set_positions(me, points)
            me.update()
        me.calc_loop_triangles()
        tris = MIO.triangles(me)
    finally:
        if points is not None:
            bpy.data.meshes.remove(me)
    return tris


class Surface:
    """The meshes weights are copied from, joined: points in world space (with `shaped`, as their shape keys put
    them), triangles and per-vertex weights. `held`: the (V, K) joints and weights of each source, to use in place
    of those in its vertex groups. The nearest points are looked up around the middle of the surface, since the tree
    holds float32 positions: far from the world's origin, they would lose their precision. `rounding`: more than the
    distance by which a nearest point can be off. `placed`: the points of each source in world space, in place of
    where its object stands."""

    def __init__(self, sources: list, joint_index: dict[str, int], shaped: bool = False, held: list | None = None,
                 placed: list | None = None):
        points, tris, joints, weights = [], [], [], []
        offset = 0
        for i, obj in enumerate(sources):
            p = _world_points(obj, shaped) if placed is None else np.asarray(placed[i], np.float64)
            j, w = _source_weights(obj, joint_index) if held is None else held[i]
            points.append(p)
            tris.append(_triangles(obj, _shaped_points(obj) if shaped and obj.data.shape_keys else None) + offset)
            joints.append(j)
            weights.append(w)
            offset += len(p)
        k = max(j.shape[1] for j in joints)
        self.points = np.concatenate(points)
        self.tris = np.concatenate(tris)
        self.joints = np.concatenate([np.pad(j, ((0, 0), (0, k - j.shape[1]))) for j in joints])
        self.weights = np.concatenate([np.pad(w, ((0, 0), (0, k - w.shape[1]))) for w in weights])
        self.middle = (self.points.min(axis=0) + self.points.max(axis=0)) / 2.0
        around = self.points - self.middle
        self.rounding = 8.0 * float(np.finfo(np.float32).eps) * float(np.abs(around).max())
        self.tree = BVHTree.FromPolygons(around.tolist(), self.tris.tolist(), all_triangles=True)

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The nearest point on the surface to each of `points`, and the triangle it lies in."""
        loc = np.empty((len(points), 3), np.float64)
        tri = np.empty(len(points), np.int64)
        find = self.tree.find_nearest
        for i, p in enumerate((points - self.middle).tolist()):
            hit, _, index, _ = find(p)
            loc[i], tri[i] = hit, index
        return loc + self.middle, tri

    def corners_at(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 3) the corners of the triangle that holds the nearest point on the surface to each of `points`, and
        that point's barycentric weights."""
        loc, tri = self.nearest(points)
        corners = self.tris[tri]
        return corners, B.barycentric(loc, self.points[corners[:, 0]], self.points[corners[:, 1]],
                                      self.points[corners[:, 2]])

    def weights_at(self, points: np.ndarray, joint_count: int):
        return B.interpolate(*self.corners_at(points), self.joints, self.weights, joint_count)


def dna_influences(body) -> int:
    """The body DNA mesh's limit of joints per vertex, or DEFAULT_INFLUENCES when it gives none or can't be
    read."""
    try:
        mi = int(body[PROP_MESH_INDEX])
        return int(read_dna(body[PROP_DNA_PATH], blend_shapes=False, meshes={mi}).meshes[mi].max_influences) \
            or DEFAULT_INFLUENCES
    except Exception:
        return DEFAULT_INFLUENCES


def _group_mask(obj, name: str) -> np.ndarray | None:
    """(V,) each vertex's weight in the vertex group `name` of `obj` (0 outside it), or None without one."""
    vg = obj.vertex_groups.get(name)
    if vg is None:
        return None
    mask = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                mask[v.index] = g.weight
    return mask


def _write_groups(obj, names: list[str], rows, joints, weights) -> None:
    """Replace the vertex groups of `obj` named after a joint of the rig with the new weights; others stay."""
    bone_names = set(names)
    for vg in list(obj.vertex_groups):
        if vg.name in bone_names:
            obj.vertex_groups.remove(vg)
    for j in np.unique(joints):
        at = joints == j
        vg = obj.vertex_groups.new(name=names[int(j)])
        for r, w in zip(rows[at].tolist(), weights[at].tolist()):
            vg.add((r,), w, "REPLACE")


def _active_armatures(obj) -> list:
    return [m for m in obj.modifiers if m.type == "ARMATURE" and (m.show_viewport or m.show_render)]


def _own_armature(obj, arm):
    """The Armature modifier of `obj` that `_attach` sets to `arm`: its active one, else one already on `arm`, else
    its first; None when it has none."""
    mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
    active = _active_armatures(obj)
    return active[0] if active else next((m for m in mods if m.object == arm), mods[0] if mods else None)


def _attach(obj, arm, arm_inverse: Matrix):
    """Parent `obj` to `arm` where it stands, deformed by an Armature modifier on `arm`: the one it has (the
    active one, where it is in its stack, set to deform the whole mesh by its vertex groups), else a new one first
    in its stack. The parent inverse keeps the whole world transform, so a rig's non-uniform scale can't shear
    the mesh out of place. Returns the modifier."""
    world = obj.matrix_world.copy()
    basis = obj.matrix_basis.copy()
    obj.parent = arm
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = arm_inverse @ world @ basis.inverted()
    mod = _own_armature(obj, arm)
    if mod is None:
        mod = obj.modifiers.new("Armature", "ARMATURE")
        if obj.modifiers[0] != mod:
            with bpy.context.temp_override(**window_override(), object=obj, active_object=obj):
                bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    mod.object = arm
    mod.show_viewport = mod.show_render = True
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False
    mod.use_multi_modifier = False
    mod.vertex_group = ""
    mod.invert_vertex_group = False
    obj[rig.PROP_BOUND] = True
    return mod


def _unfit(obj) -> str:
    """Why `obj`, a mesh to bind or a garment to copy weights from, isn't where its vertices and its one Armature
    modifier put it, or "" when it is."""
    if any(m.type == "MIRROR" and (m.show_viewport or m.show_render) for m in obj.modifiers):
        return f"{obj.name} has a Mirror modifier: apply it first, so each side takes the weights of its own side"
    active = _active_armatures(obj)
    if len(active) > 1:                              # both would deform it
        return (f"{obj.name} has {len(active)} active Armature modifiers "
                f"({', '.join(m.name for m in active)}): keep one, or turn the others off")
    moving = [c.name for c in obj.constraints if not c.mute and c.influence > 0.0]
    if moving:                                       # they'd keep moving it on top of the rig
        return f"{obj.name} is moved by object constraints ({', '.join(moving)}): apply or turn them off first"
    try:
        obj.matrix_basis.inverted()
    except ValueError:
        return f"{obj.name} has a scale of zero: fix its transform first"
    keys = obj.data.shape_keys
    if keys is not None and not keys.use_relative:
        return f"{obj.name} has absolute shape keys: only relative shape keys can be read"
    return ""


def _refusal(obj, bone_names: set[str]) -> str:
    """Why `obj` can't be bound as it is, or "" when it can."""
    if obj.mode == "EDIT":                           # no weight can be written there: its old ones would only be lost
        return f"{obj.name} is in Edit Mode: go back to Object Mode first"
    others = [o.name for o in bpy.data.objects if o.data == obj.data and o != obj]
    if others:                                       # the weights live in the mesh: they'd change there too
        return (f"{obj.name} shares its mesh with {', '.join(others)}: make it single user "
                "(Object > Relations > Make Single User)")
    why = _unfit(obj)
    if why:
        return why
    keys = obj.data.shape_keys
    masked = [kb.name for kb in (keys.key_blocks if keys else ()) if kb.vertex_group in bone_names]
    if masked:                                       # binding replaces that group, and the key's shape with it
        return (f"{obj.name}'s shape keys {', '.join(masked)} are masked by vertex groups named after joints: "
                "rename those groups first")
    return ""


def bind_meshes(arm, targets: list, *, from_head: bool = False, hair: str = "NONE", hair_group: str = "hair",
                band_start: float = -0.5, band_end: float = 0.0, max_influences: int = 0,
                hide_body: bool = False, skins: list | None = None) -> tuple[int, int, list[str]]:
    """Skin `targets` to `arm` with the weights of its body (and head, `from_head`), as Bind to Body does. Returns
    (the vertices bound, the joints kept per vertex, notes). Every mesh is checked and weighted before any is changed:
    raises Refused, changing nothing. `skins`: (mesh, its points in world space) to copy the weights from, the body
    first, in place of the rig's body and head (`from_head` is then left to the caller)."""
    if skins:
        sources, placed = [o for o, _ in skins], [co for _, co in skins]
    else:
        sources, placed = [character_mesh(arm, "body")], None
    body = sources[0]
    if from_head and not skins:
        head = character_mesh(arm, "head")
        if head is None:
            raise Refused(f"{arm.name} holds no head skin mesh (head_lod<n>_mesh): to copy weights from the head, "
                          "assemble the head and the body with Combine Skeletons")
        sources.append(head)
    names = [b.name for b in arm.data.bones]
    try:
        arm_inverse = arm.matrix_world.inverted()
    except ValueError:
        raise Refused(f"{arm.name} has a scale of zero: fix its transform first") from None
    for obj in targets:                              # nothing is changed until every mesh can be bound
        why = _refusal(obj, set(names))
        if why:
            raise Refused(why)
    if hair == "GROUP" and hair_group in names:
        raise Refused(f"The hair group can't be named after a joint ({hair_group})")
    band_ends = None
    if hair != "NONE":
        missing = [n for n in (NECK_JOINT, HEAD_JOINT) if n not in arm.data.bones]
        if missing:
            raise Refused(f"{arm.name} has no {' or '.join(missing)} joint for the hair band")
        mw = np.array(arm.matrix_world, np.float64)
        band_ends = [mw[:3, :3] @ np.array(arm.data.bones[n].head_local) + mw[:3, 3] for n in (NECK_JOINT, HEAD_JOINT)]

    joint_index = {n: i for i, n in enumerate(names)}
    cap = max_influences or dna_influences(body)
    surface = Surface(sources, joint_index, placed=placed)
    notes, count, results = [], 0, []
    for obj in targets:                              # weigh every mesh before changing any
        points = _world_points(obj, shaped=True)
        rows, joints, weights = surface.weights_at(points, len(names))
        if band_ends is not None:
            mask = np.ones(len(points)) if hair == "MESH" else _group_mask(obj, hair_group)
            if mask is None:
                notes.append(f"{obj.name} has no {hair_group} group")
            else:
                amount = B.band(points, *band_ends, band_start, band_end) * mask
                rows, joints, weights = B.hand_over(rows, joints, weights, amount, joint_index[HEAD_JOINT],
                                                    len(names))
        rows, joints, weights = B.limit(rows, joints, weights, cap)
        bare = len(points) - len(np.unique(rows))
        if bare:
            raise Refused(f"{bare} vertices of {obj.name} would get no weight: the body under them has none. Nothing "
                          "was changed")
        results.append((obj, rows, joints, weights))
        count += len(points)
    for obj, rows, joints, weights in results:
        _write_groups(obj, names, rows, joints, weights)
        _attach(obj, arm, arm_inverse)
        if PROP_GARMENT in obj:                      # it follows the body now, not a garment
            del obj[PROP_GARMENT]
    if hide_body:
        for o in arm.children:
            if o.type == "MESH" and o.get(PROP_ROLE) == "body" and rig.PROP_PREVIEW_MESH not in o:
                o.hide_render = True
                try:
                    o.hide_set(True)
                except RuntimeError:                 # not in this view layer
                    o.hide_viewport = True
    return count, cap, notes


class MFB_OT_bind_to_body(bpy.types.Operator):
    """Skin the selected meshes (clothes, hair, accessories) to a character's rig, with the weights of its body"""
    bl_idname = "mfb.bind_to_body"
    bl_label = "Bind to Body"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body)",
                             options={"SKIP_SAVE"})
    from_head: BoolProperty(
        name="Copy From Head Too",
        description="Vertices nearer the head mesh than the body take the head's weights, face joints included. "
                    "Needs a character assembled with Combine Skeletons")
    hair: EnumProperty(
        name="Hair", default="NONE",
        items=(("NONE", "None", "No vertex is handed over to the head joint"),
               ("GROUP", "Vertex Group", "The vertices of a vertex group (by its weight) are hair"),
               ("MESH", "Whole Meshes", "Every selected mesh is hair")),
        description="Which vertices follow the head joint above the neck")
    hair_group: StringProperty(name="Hair Group", default="hair",
                               description="Name of the vertex group that marks hair on each selected mesh")
    band_start: FloatProperty(
        name="Band Start", default=-0.5, soft_min=-2.0, soft_max=2.0, step=10,
        description="Where hair starts to follow the head joint, along the neck: 0 at neck_01, 1 at head")
    band_end: FloatProperty(
        name="Band End", default=0.0, soft_min=-2.0, soft_max=2.0, step=10,
        description="Where hair follows only the head joint, along the neck: 0 at neck_01, 1 at head")
    max_influences: IntProperty(
        name="Influences per Vertex", default=0, min=0, max=32,
        description="Joints kept per vertex, the largest weights first. 0: the body DNA's limit "
                    f"({DEFAULT_INFLUENCES} when it gives none)")
    hide_body: BoolProperty(
        name="Hide Body", default=False,
        description="Hide the character's body meshes in the viewport and in renders (they stay in the rig, "
                    "and Export to Unreal still writes them)")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        if not self.armature:
            arm = _pick_rig(context, "")
            if arm is None:
                rigs = body_rigs(context.scene)
                parents = {o.parent for o in context.selected_objects if o.parent in rigs}
                arm = next(iter(parents)) if len(parents) == 1 else next(iter(rigs), None)
            self.armature = arm.name if arm else ""
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "from_head")
        layout.prop(self, "hair")
        if self.hair != "NONE":
            if self.hair == "GROUP":
                layout.prop(self, "hair_group")
            col = layout.column(align=True)
            col.prop(self, "band_start")
            col.prop(self, "band_end")
        layout.prop(self, "max_influences")
        layout.prop(self, "hide_body")

    def execute(self, context):
        arm = _pick_rig(context, self.armature)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a rig with an assembled body in this scene"
                        if self.armature else "Pick the character's rig: make it the active object, or set Rig")
            return {"CANCELLED"}
        targets, skipped = _targets(context.selected_objects)
        skipped += [why for why in map(_on_a_joint, targets) if why]
        targets = [o for o in targets if not _on_a_joint(o)]
        no_head = self.from_head and character_mesh(arm, "head") is None
        if not targets and not no_head:                  # without the head, bind_meshes says so first
            self.report({"ERROR"}, "Select the meshes to bind" + (f" ({'; '.join(skipped)})" if skipped else ""))
            return {"CANCELLED"}
        try:
            count, cap, notes = bind_meshes(arm, targets, from_head=self.from_head, hair=self.hair,
                                            hair_group=self.hair_group, band_start=self.band_start,
                                            band_end=self.band_end, max_influences=self.max_influences,
                                            hide_body=self.hide_body)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        notes = skipped + notes
        msg = f"Bound {len(targets)} mesh{'es' if len(targets) > 1 else ''} ({count} vertices) to {arm.name}, " \
              f"up to {cap} joints per vertex"
        self.report({"WARNING"} if notes else {"INFO"}, msg + (f". {'; '.join(notes)}" if notes else ""))
        return {"FINISHED"}


class MFB_PT_bind(bpy.types.Panel):
    bl_label = "Bind to Body"
    bl_idname = "MFB_PT_bind"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Skins the selected meshes (clothes, hair)")
        col.label(text="to a character's rig, with its body's weights.")
        rigs = body_rigs(context.scene)
        n = sum(1 for o in context.selected_objects if o.type == "MESH" and not _is_character_mesh(o))
        if not rigs:
            layout.label(text="Assemble a character with a body first", icon="INFO")
        elif not n:
            layout.label(text="Select the meshes to bind", icon="INFO")
        else:
            layout.label(text=f"{n} mesh{'es' if n > 1 else ''} selected", icon="MESH_DATA")
        row = layout.row()
        row.enabled = bool(rigs and n)
        row.operator(MFB_OT_bind_to_body.bl_idname, icon="MOD_ARMATURE")
        from . import garment, garment_atlas, refit      # they import this module
        garment.draw_panel(layout, context)
        refit.draw_panel(layout, context, rigs, n)
        garment_atlas.draw_panel(layout, context)
        row = layout.row()
        row.enabled = bool(rigs) and any(o.type == "MESH" for o in context.selected_objects)
        row.operator("mfb.penetration_report", icon="MOD_PHYSICS")
        row = layout.row()
        row.enabled = bool(rigs) and any(o.type == "MESH" for o in context.selected_objects)
        row.operator("mfb.push_out", icon="MOD_DISPLACE")
        row = layout.row(align=True)                     # Layer Check: inner garments, then the outer one
        row.enabled = sum(1 for o in context.selected_objects if o.type == "MESH") >= 2
        row.operator("mfb.layer_check", icon="MOD_CLOTH")
        row.operator("mfb.layer_push_in", icon="MOD_SHRINKWRAP")
        row = layout.row()
        row.enabled = bool(rigs and n)
        row.operator("mfb.find_covered_skin", icon="MOD_MASK")
        from . import garment_lod                        # it imports this module
        garment_lod.draw_panel(layout, context)


CLASSES = (MFB_OT_bind_to_body, MFB_PT_bind)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

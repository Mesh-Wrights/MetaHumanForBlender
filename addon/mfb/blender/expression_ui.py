"""Expression Editor: reshape the neutral face, sculpt expressions, edit skin weights, match joints.

Works on a head assembled by the Character Assembler. Edits go to the head's working DNA
(shared with the Pose Editor) and show live through RigLogic.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from mathutils import kdtree

from . import meshio as MIO
from ..core import dna_edit as E
from ..core import expression as X
from ..core import mirror as M
from ..core import normals as N
from ..core import topology as T
from ..core import wrap as W
from ..core.space import UNIT_TO_METRES, Space
from ..dna.reader import read_dna
from ..dna.writer import write_dna
from . import game_lod as G
from . import build, ctx, keying, pose_ui, rig
from .ctx import set_mode

COLOURS = (("NONE", "None", "", "BLANK1", 0), ("RED", "Red", "", "COLORSET_01_VEC", 1),
           ("ORANGE", "Orange", "", "COLORSET_02_VEC", 2), ("GREEN", "Green", "", "COLORSET_03_VEC", 3),
           ("BLUE", "Blue", "", "COLORSET_04_VEC", 4), ("PURPLE", "Purple", "", "COLORSET_06_VEC", 5))
COLOUR_ICON = {c[0]: c[3] for c in COLOURS}
EYE_WORDS = ("eye", "blink", "squint", "lid", "look", "pupil")


def _st(context):
    return context.scene.mfb_expr


def _arm(context):
    a = _st(context).armature
    return a if a and a.type == "ARMATURE" and a.get("mfb_head_dna") else None


def _dna(arm):
    return pose_ui.working_dna(arm, "head")


def _head_meshes(arm, lod=0) -> list:
    """The assembled head meshes of a LOD (one, unless the head was duplicated): never a mesh a game LOD preview
    built (it goes away when the preview ends), nor a mesh the assembler didn't make."""
    return [o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == f"head_lod{lod}_mesh"
            and G.PROP_BUILT not in o and "mfb_mesh_index" in o and o.get("mfb_role", "head") == "head"]


def _head_mesh(arm, lod=0):
    """The assembled head mesh of a LOD, or None."""
    return next(iter(_head_meshes(arm, lod)), None)


def ex_commit(context, message: str, also=()) -> None:
    """Write the head working copy (with those of `also`: see pose_ui.commit), refresh the live rig and the
    expression list."""
    st = _st(context)
    arm = _arm(context)
    pstate = context.scene.mfb_pose
    if pose_ui.holds_another(context, arm, "head"):
        # the Pose Editor holds another rig at a pose being edited (a body pose, say): it stays on it. Showing the
        # head would leave that rig held, where Finish Editing no longer found it, and its correctives stopped
        pose_ui.commit(context, message, also, item=(arm, "head"))
    else:
        pstate.armature, pstate.kind = arm, "head"
        pose_ui.commit(context, message, also)      # it makes the expression list again too (dna_edited)
    st.status = message


_reach_cache: dict[tuple[str, int], tuple[object, int, X.LODReach]] = {}


def _reach(arm, lod: int) -> X.LODReach | None:
    """What each expression moves at `lod`, once the working DNA is in memory (None before)."""
    if not pose_ui.has_working_dna(arm, "head"):
        return None
    dna = _dna(arm)
    hit = _reach_cache.get((rig.owner_key(arm), lod))
    if hit is None or hit[0] is not dna or hit[1] != pose_ui.commits:
        hit = _reach_cache[(rig.owner_key(arm), lod)] = (dna, pose_ui.commits, X.lod_reach(dna, lod))
    return hit[2]


def dna_edited(context, arms) -> None:
    """After an edit of these heads' working DNA (pose_ui.commit calls this, for the Pose Editor's edits as for this
    editor's). A Pose Editor edit can number the correctives' controls anew: a solver on a new driver joint puts 4
    raw controls before them all, and a pose or solver deleted takes the correctives that read it along. The working
    DNA is still the same object, so what is kept per DNA is dropped here, and the expression list, which holds each
    expression's control, is made again when it is of one of these heads: else Preview Selected, Select Branch or
    Copy Joints would take another corrective than the one selected."""
    for arm in arms:
        _graphs.pop(rig.owner_key(arm), None)
    _overlaps.clear()
    if _st(context).armature in arms:
        _refresh(context)


def _refresh(context) -> None:
    st = _st(context)
    arm = _arm(context)
    _reach_cache.clear()                        # edits change what each LOD keeps
    keep = {e.name: (e.locked, e.colour) for e in st.expressions}       # by name: another DNA numbers them anew
    selected = _current(context)
    selected = selected.name if selected is not None else ""            # by name too: its row may be another
    st.expressions.clear()
    if arm is None:
        return
    graph = X.expression_graph(_dna(arm))
    for c, e in sorted(graph.items(), key=lambda kv: (kv[1].is_psd, kv[1].name)):
        item = st.expressions.add()
        item.name, item.control, item.is_psd = e.name, c, e.is_psd
        item.locked, item.colour = keep.get(e.name, (False, "NONE"))
    row = next((i for i, e in enumerate(st.expressions) if e.name == selected), -1)
    # an expression that is gone (or another head, which may have fewer): a row that is there
    st.expr_index = row if row >= 0 else min(max(st.expr_index, 0), max(len(st.expressions) - 1, 0))


def _graph(arm):
    return X.expression_graph(_dna(arm))


_graphs: dict = {}          # armature: (weak reference to its working DNA, its expression graph), for the panel


def _panel_graph(arm):
    """The expression graph of the working DNA already in memory, built once per DNA; None before it is read (the
    panel never reads a DNA file)."""
    if not pose_ui.has_working_dna(arm, "head"):
        return None
    dna = _dna(arm)
    hit = _graphs.get(rig.owner_key(arm))
    if hit is None or hit[0]() is not dna:
        hit = _graphs[rig.owner_key(arm)] = (weakref.ref(dna), X.expression_graph(dna))
    return hit[1]


_overlaps: dict = {}        # (armature, control, strength, locks): (weak reference to the DNA read, X.keep_overlaps)


def _keep_overlaps(arm, control: int, st, locked=frozenset()) -> list:
    """X.keep_overlaps for an edit of `control` with the editor's propagation, strength and locks (plus `locked`):
    the poses Keep Combinations can't keep. Empty unless it is Keep Combinations. Kept while the working DNA is the
    same object, so the panel can show it."""
    if st.propagation != "KEEP" or st.strength == 0:
        return []
    dna = _dna(arm)
    lock = frozenset({e.control for e in st.expressions if e.locked} | set(locked))
    key = (rig.owner_key(arm), control, round(st.strength, 6), lock)
    hit = _overlaps.get(key)
    if hit is None or hit[0]() is not dna:
        if len(_overlaps) > 64:
            _overlaps.clear()
        hit = _overlaps[key] = (weakref.ref(dna), X.keep_overlaps(X.expression_graph(dna), control,
                                                     len(dna.definition.raw_control_names), st.strength, set(lock)))
    return hit[1]


def _overlap_note(missed: dict[str, int]) -> str:
    """The status note for the poses Keep Combinations couldn't keep ({expression: count}) in the shapes applied."""
    if not missed:
        return ""
    if len(missed) == 1:
        (name, n), = missed.items()
        return (f"; Keep Combinations can't keep {n} combined poses of {name} (select it and click the list button "
                f"under Propagation Strength)")
    return (f"; Keep Combinations can't keep {sum(missed.values())} combined poses of {len(missed)} of these "
            f"expressions (select one and click the list button under Propagation Strength)")


def _overlap_targets(context, arm, graph) -> list:
    """The expressions the panel warns about: the selected one (Apply From Mesh), and the one Apply Sculpt would
    edit, when that is another."""
    e = _current(context)
    out = [e.control] if e is not None and e.control in graph else []
    sculpt, _ = _pick_sculpt(context, arm, graph)
    control = _sculpt_control(sculpt, graph) if sculpt is not None else None
    if control is not None and control not in out:
        out.append(control)
    return out


REPORT_PROP = "mfb_keep_report"     # on a Text the list operator wrote: which it may write again


def _current(context):
    st = _st(context)
    return st.expressions[st.expr_index] if 0 <= st.expr_index < len(st.expressions) else None


def _evaluated_coords(context, obj) -> np.ndarray:
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    co = MIO.positions(me)
    ev.to_mesh_clear()
    return co


def _edges(me) -> np.ndarray:
    """(E, 2) the vertex numbers of a mesh's edges."""
    return MIO.edges(me, np.int32)


def _evaluated_topology(context, obj) -> tuple[int, np.ndarray]:
    """(vertex count, edges) of the object after its modifiers, in the current pose: those of _evaluated_coords'
    points."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    out = len(me.vertices), _edges(me)
    ev.to_mesh_clear()
    return out


def _reordered(name: str, mesh, edges, bare: set | None = None) -> bool:
    """Whether the mesh `name`, which has the DNA mesh's vertex count, has its vertices in another order, as its edges
    tell. One without edges can't be told: it isn't refused, and its name goes in `bare` (see _warn_unchecked)."""
    if bare is not None and not len(edges):
        bare.add(name)
    return len(T.out_of_place(edges, mesh.faces, mesh.layout_positions, len(mesh.positions))) > 0


def _warn_unchecked(op, bare: set) -> None:
    """Once their points are used, name the meshes whose vertex order couldn't be checked."""
    for name in sorted(bare):
        op.report({"WARNING"}, f"{name} has no edges: its vertex order couldn't be checked")


def _modifier_changes(context, head, mesh, bare: set | None = None) -> str:
    """What a modifier on the head changes, in the current pose, so that its points no longer match its DNA mesh's one
    by one: "vertex count", "vertex order", or "". `bare`: see _reordered."""
    n, edges = _evaluated_topology(context, head)
    if n != len(mesh.positions):
        return "vertex count"
    return "vertex order" if _reordered(head.name, mesh, edges, bare) else ""


def _basis_coords(obj) -> np.ndarray:
    return MIO.basis_positions(obj.data)


def _space(arm, dna):
    return rig.character_space(arm, dna)


def _to_dna(space, d_blender):
    return (np.asarray(d_blender, np.float64) / space.s) @ space.C


def _to_blender(space, d_dna):
    return (np.asarray(d_dna, np.float64) @ space.C.T) * space.s


def _set_raw(arm, values: dict[str, float]) -> None:
    """Drive the face from raw attributes (Raw mode), all others at zero."""
    rt = rig.runtime(arm, "head")
    root = arm.pose.bones.get(rig.FACE_ROOT)
    arm[rig.PROP_DRIVE] = "RAW"
    for attr in rt.raw_attrs:
        if "_q" not in attr:
            root[attr] = float(values.get(attr, 0.0))
    rig.hold_life(arm)                  # the face as posed, with no Blink and Eye Life on top
    rig.update_rig(arm, force=True)
    bpy.context.view_layer.update()
    st = getattr(bpy.context.scene, "mfb_expr", None)
    if st is not None and st.armature == arm and G.previewing(arm):     # the preview's face rig runs now
        st.status = _preview_status(G.preview_lod(arm), G.built_count(arm), True)


def _show_raw(arm, values: dict[str, float]) -> None:
    """_set_raw for a face the user is shown (Preview Selected, Neutral, a bookmark): _set_raw evaluates it already,
    so nothing else would ask the 3D Viewports to redraw, and they could keep showing the face as it was (#33).
    Operators that pose the face only to measure it call _set_raw alone, and leave the face root's keys as they are."""
    rig.drop_seed_keys(arm)                    # or the next frame change puts every attribute back at 0 (#105)
    _set_raw(arm, values)
    ctx.redraw_3d_views()


def _expression_values(arm, graph, control) -> dict[str, float]:
    """The raw attributes that pose an expression: its raw controls at 1, through nested correctives. For one an RBF
    pose or ML control also drives (X.raw_inputs gives None), only the raw controls among its inputs."""
    d = _dna(arm).definition
    e = graph[control]
    controls = X.raw_inputs(graph, control, len(d.raw_control_names))
    if controls is None:
        controls = e.inputs if e.is_psd else [control]
    return {rig.raw_attr_name(d.raw_control_names[c]): 1.0 for c in controls if c < len(d.raw_control_names)}


class _KeyJournal:
    """What shape-key writes changed on one mesh, to give it back (Apply Collection undoes a batch that fails)."""

    def __init__(self, obj):
        self.obj = obj
        self.had_keys = obj.data.shape_keys is not None
        self.channels = dict(obj["mfb_shape_channels"]) if "mfb_shape_channels" in obj else None
        self.keys: dict[str, np.ndarray | None] = {}       # key name: its points before, None for a new key

    def record(self, key, created: bool) -> None:
        if key.name not in self.keys:
            co = None
            if not created:
                co = MIO.key_positions(key)
            self.keys[key.name] = co

    def restore(self) -> None:
        obj = self.obj
        if not self.had_keys:
            obj.shape_key_clear()
        elif obj.data.shape_keys is not None:
            blocks = obj.data.shape_keys.key_blocks
            for name, co in self.keys.items():
                key = blocks.get(name)
                if key is not None and co is None:
                    obj.shape_key_remove(key)
                elif key is not None:
                    MIO.set_key_positions(key, co)
        if self.channels is None:
            obj.pop("mfb_shape_channels", None)
        else:
            obj["mfb_shape_channels"] = self.channels
        obj.data.update()


def _update_shape_key(obj, name: str, basis_b: np.ndarray, delta_b: np.ndarray, channel: int = -1,
                      journal: _KeyJournal | None = None) -> None:
    """Write a channel's shape into the mesh's shape key for it, creating the key if needed."""
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    recorded = dict(obj.get("mfb_shape_channels", {}))
    key_name = next((k for k, c in recorded.items() if c == channel), None) if channel >= 0 else None
    key = obj.data.shape_keys.key_blocks.get(key_name or name)
    if key is not None and channel >= 0 and recorded.get(key.name, channel) != channel:
        key = None                                                  # another channel's, whatever its name
    created = key is None
    if created:
        key = obj.shape_key_add(name=name, from_mix=False)          # Blender may shorten the name
        if channel >= 0:
            recorded[key.name] = channel
            obj["mfb_shape_channels"] = recorded
    if journal is not None:
        journal.record(key, created)
    MIO.set_key_positions(key, basis_b + delta_b)
    obj.data.update()


# --------------------------------------------------------------------------- property groups


class MFB_ExprItem(bpy.types.PropertyGroup):
    name: StringProperty()
    control: IntProperty()
    is_psd: BoolProperty()
    locked: BoolProperty(name="Locked", description="Propagation never changes a locked expression")
    colour: EnumProperty(name="Colour", items=COLOURS)
    marked: BoolProperty()                      # part of the selected branch


class MFB_Bookmark(bpy.types.PropertyGroup):
    name: StringProperty()
    values: StringProperty()                    # JSON {raw attribute: value}


def _get_game_lod(self) -> int:
    arm = self.armature
    return G.game_lod(arm) if arm is not None else 0


def _set_game_lod(self, value: int) -> None:
    arm = self.armature
    if arm is not None and arm.get("mfb_head_dna"):
        lod, moved = G.set_game_lod(arm, _dna(arm), value)
        if moved is not None:
            self.status = _preview_status(lod, *moved)


class MFB_ExprState(bpy.types.PropertyGroup):
    armature: PointerProperty(type=bpy.types.Object, name="Head Rig",
                              poll=lambda s, o: o.type == "ARMATURE" and bool(o.get("mfb_head_dna")))
    game_lod: IntProperty(name="Game LOD", min=0, max=7, get=_get_game_lod, set=_set_game_lod,
                          description="The level of detail the game shows this face at. The editor shows which "
                                      "shapes, joints and wrinkle maps of each expression still work there")
    mode: EnumProperty(name="Editing Mode", items=(
        ("NEUTRAL", "Neutral Pose", "Reshape the face at rest"),
        ("EXPRESSION", "Expression Poses", "Sculpt what an expression looks like"),
        ("SKIN", "Skin Weights", "Paint how the face follows its joints"),
        ("JOINTS", "Joints Matching", "Fit the joints to a reshaped face")))
    expressions: CollectionProperty(type=MFB_ExprItem)
    expr_index: IntProperty()
    filter_psd: BoolProperty(name="Correctives", default=True)
    isolate: BoolProperty(name="Isolate Selected Branch", description="Show only the selected expression's "
                          "upstream and downstream expressions")
    highlight: BoolProperty(name="Highlight Last Selected", default=True)
    propagation: EnumProperty(name="Propagation", items=(
        ("KEEP", "Keep Combinations", "Subtract the edit from downstream correctives so combined poses look the same"),
        ("CARRY", "Carry Into Combinations", "Leave correctives alone so the edit shows in every combination")))
    strength: FloatProperty(name="Propagation Strength", default=1.0, min=0.0, max=1.0,
                            description="Advanced: how much of the edit propagation removes from correctives")
    match_joints: BoolProperty(name="Match Joints", default=True, description="Move joints with the reshaped face")
    transfer_lods: BoolProperty(name="Update Lower LODs", default=True)
    follow_eyes: BoolProperty(name="Eyes and Teeth Follow", default=False, description=(
        "Apply Neutral and Neutral From Mesh with Same Topology: move the eyeballs with the lids around them, and the "
        "teeth, tongue and saliva with the line between the lips, the joints inside them too. Off, they and those "
        "joints stay where they are. The lashes and the other small parts on the skin always follow it. With Any "
        "Topology they all follow"))
    neck: EnumProperty(name="Neck", default="KEEP", description="What gives way where the head meets the body", items=(
        ("KEEP", "Keep Seam", "The head gives way: its neck edge stays on the body's, and the edit fades in over the "
                              "2 cm next to it (more for an edit that moves it over 1 cm)"),
        ("BODY", "Body Follows", "The body gives way: its neck edge goes where the edit puts the head's, at every LOD, "
                                 "the change fading out over the 2 cm of body next to it (more for a move over 1 cm). "
                                 "Needs a body with its live rig, and Update Lower LODs"),
        ("FREE", "Free", "Neither: the edit applies as it is, and a warning says how far it leaves the head off the "
                         "body")))
    keep_neck_seam: BoolProperty(default=True, options={"HIDDEN"})      # in 1.0.9's files, before `neck` (_on_load)
    keep_sculpt: BoolProperty(name="Keep Sculpt Mesh", default=False)
    source_mesh: PointerProperty(type=bpy.types.Object, name="Mesh", poll=lambda s, o: o.type == "MESH",
                                 description="A mesh with the head's LOD 0 topology, for Apply From Mesh or "
                                             "Neutral From Mesh: a scan wrapped to the head, another sculpt... "
                                             "Neutral From Mesh also takes a head of any topology")
    source_topology: EnumProperty(name="Topology", items=(
        ("SAME", "Same Topology", "The mesh has the head's LOD 0 vertices, in the same order: the head takes their "
                                  "places"),
        ("ANY", "Any Topology", "The mesh is a head of its own (a sculpt, a scan, a generated model), placed over "
                                "this one: the head is wrapped onto it, guided by the landmarks placed on it")),
        description="What Neutral From Mesh takes")
    wrap_face_only: BoolProperty(name="Face Region Only", description="Any Topology: only the face region Fit Report "
                                 "measures (or the head's MFB Fit Region vertex group) takes the shape of the mesh; "
                                 "the skull, ears and neck follow smoothly. For a mesh with hair over its skull")
    fit_reference: PointerProperty(type=bpy.types.Object, name="Reference", poll=lambda s, o: o.type == "MESH",
                                   description="Fit Report: the mesh to measure the head against, any topology "
                                               "(a head conformed elsewhere, a scan...)")
    fit_colours: BoolProperty(name="Colour the Head", default=True,
                              description="Fit Report: show the distances on the head, in its MFB Fit Distance "
                                          "colour attribute (Viewport Shading > Color > Attribute)")
    fit_full_mm: FloatProperty(name="Red At (mm)", default=10.0, min=0.1, soft_max=50.0,
                               description="Fit Report: the distance shown in red; 0 mm is blue")
    transfer_size: EnumProperty(name="Resolution", default="4096", items=(
        ("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", ""), ("8192", "8192", "")),
        description="Transfer Texture: the size of the new base colour texture, in pixels")
    transfer_distance_mm: FloatProperty(name="Ray Distance (mm)", default=20.0, min=0.1, soft_max=100.0,
                                        description="Transfer Texture: how far from the head's surface, outside "
                                                    "and inside, the selected meshes are looked for")
    transfer_feather: IntProperty(name="Feather", default=4, min=0, soft_max=20,
                                  description="Transfer Texture: how many rings of vertices the border of the "
                                              "region fades over")
    seam_match_side: EnumProperty(name="Changes", default="BODY", items=(
        ("BODY", "Body", "The body's texture changes to meet the head's at the neck: a painted head stays as it is"),
        ("HEAD", "Head", "The head's texture, and its wrinkle colour maps, change to meet the body's"),
        ("BOTH", "Both", "Both change, meeting halfway")),
        description="Neck Seam Match: which texture changes")
    seam_match_band_cm: FloatProperty(name="Band (cm)", default=3.0, min=0.2, soft_max=10.0,
                                      description="Neck Seam Match: how far from the neck seam, across the mesh, the "
                                                  "change fades out")
    source_collection: PointerProperty(type=bpy.types.Collection, name="Collection",
                                       description="Meshes named <expression> or SCULPT_<expression>, for "
                                                   "Apply Collection")
    mirror_direction: EnumProperty(name="Mirror Direction", items=(
        ("L_TO_R", "Left to Right", "Copy the face's left side (the L expressions) to its right"),
        ("R_TO_L", "Right to Left", "Copy the face's right side (the R expressions) to its left")),
        description="Mirror: which side of the face is copied to the other")
    mirror_strength: FloatProperty(name="Mirror Strength", default=1.0, min=0.01, max=1.0,
                                   description="Mirror only: how much of the mirrored movement the other side gets "
                                               "(0.9 makes it a little weaker). Make Symmetrical always copies the "
                                               "whole half")
    copy_target: StringProperty(name="Copy Joints To", description="Expression name that receives the joint motion")
    bookmarks: CollectionProperty(type=MFB_Bookmark)
    bookmark_index: IntProperty()
    bookmark_name: StringProperty(name="Bookmark Name")
    rom_step: IntProperty(name="Frames per Expression", default=4, min=2, max=48)
    file_path: StringProperty(name="File", subtype="FILE_PATH")
    export_up: EnumProperty(name="Export Up Axis", items=(("Y", "Y-up", ""), ("Z", "Z-up", "")))
    status: StringProperty()


# --------------------------------------------------------------------------- operators


class _ExprOp(bpy.types.Operator):
    bl_options = {"REGISTER", "UNDO"}
    # what only reads or files the editor's own state; the rest needs the live rig, so a baked character refuses it
    # (an operator may also answer for one run: bake_ok, as Bookmark does for Remove and the presets)
    BAKE_OK = ("mfb.expr_refresh", "mfb.expr_branch", "mfb.expr_lock", "mfb.expr_bookmark_file",
               "mfb.expr_settings_file", "mfb.expr_save_dna", "mfb.expr_export_fbx")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        rig.refuse_baked(cls, _arm, cls.BAKE_OK)

    @classmethod
    def poll(cls, context):
        return _arm(context) is not None


class MFB_OT_expr_load(bpy.types.Operator):
    """Load a head DNA (MetaHuman 5.6 or later), with an optional body DNA, for editing"""
    bl_idname = "mfb.expr_load"
    bl_label = "Load MetaHuman DNA"
    bl_options = {"REGISTER", "UNDO"}
    head: StringProperty(name="Head DNA", subtype="FILE_PATH")
    body: StringProperty(name="Body DNA (optional)", subtype="FILE_PATH")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=480)

    def execute(self, context):
        from .assemble import AssembleOptions, assemble
        dna = read_dna(bpy.path.abspath(self.head), geometry=False)
        if not dna.definition.gui_control_names:
            self.report({"ERROR"}, "That file has no face rig; choose a head DNA")
            return {"CANCELLED"}
        if dna.version < (2, 4) or "MH.6" not in dna.descriptor.db_name:
            self.report({"WARNING"}, f"{Path(self.head).name} is {dna.descriptor.db_name or 'unknown'} "
                                     f"(DNA {dna.version[0]}.{dna.version[1]}); the editor expects MetaHuman 5.6+ (MH.6)")
        res = assemble(AssembleOptions(head_dna=bpy.path.abspath(self.head),
                                       body_dna=bpy.path.abspath(self.body) if self.body else ""))
        _st(context).armature = res["armatures"]["head"]
        _refresh(context)
        return {"FINISHED"}


class MFB_OT_expr_refresh(_ExprOp):
    """Read the expressions of the head rig"""
    bl_idname = "mfb.expr_refresh"
    bl_label = "Refresh Expressions"

    def execute(self, context):
        _refresh(context)
        return {"FINISHED"}


class MFB_OT_expr_preview(_ExprOp):
    """Show the selected expression on the face (Raw mode, everything else at zero)"""
    bl_idname = "mfb.expr_preview"
    bl_label = "Preview Selected"

    def execute(self, context):
        arm = _arm(context)
        if _held(self, arm):
            return {"CANCELLED"}
        e = _current(context)
        _show_raw(arm, _expression_values(arm, _graph(arm), e.control) if e else {})
        return {"FINISHED"}


def _held(op, arm) -> bool:
    """True, with an error reported, while the Pose Editor holds the head: its rig doesn't run then, so a preview
    would leave the face as it is."""
    if arm.get(rig.PROP_EDITING) == "head":
        op.report({"ERROR"}, "Finish editing the pose in the Pose Editor first")
        return True
    return False


class MFB_OT_expr_neutral(_ExprOp):
    """Back to the neutral face"""
    bl_idname = "mfb.expr_neutral"
    bl_label = "Neutral"

    def execute(self, context):
        arm = _arm(context)
        if _held(self, arm):
            return {"CANCELLED"}
        _show_raw(arm, {})
        return {"FINISHED"}


class MFB_OT_expr_game_lod_preview(_ExprOp):
    """Show the face at the game LOD, with its meshes and RigLogic at that LOD. Click again to go back"""
    bl_idname = "mfb.expr_game_lod_preview"
    bl_label = "Preview Game LOD"

    def bake_ok(self, context) -> bool:
        # ending a preview (a file saved by an earlier version may hold both) is fine
        return G.previewing(_arm(context), "head")

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        if G.previewing(arm, "head"):
            G.stop(arm)                         # a baked character plays its bake again (game_lod.stop)
            st.status = "Game LOD preview off"
            return {"FINISHED"}
        if arm.get(rig.PROP_EDITING) == "head":
            self.report({"ERROR"}, "Finish editing the pose in the Pose Editor first")
            return {"CANCELLED"}
        lod = G.game_lod(arm)
        st.status = _preview_status(lod, *G.start(arm, _dna(arm), lod))
        return {"FINISHED"}


def _preview_status(lod: int, built: int, ran: bool) -> str:
    if not ran:
        return f"Showing LOD {lod} meshes only: the face rig isn't running (no face board?)"
    return f"Showing LOD {lod}" + (f" ({built} meshes built)" if built else "")


def _end_game_preview(op, arm) -> None:
    """Sculpts are made on LOD 0, where the shapes are: a game LOD preview stops first."""
    if G.previewing(arm):
        G.stop(arm)
        op.report({"INFO"}, "Game LOD preview off: sculpting works on LOD 0")


class MFB_OT_expr_sculpt(_ExprOp):
    """Make a sculpt mesh of the head in the selected expression"""
    bl_idname = "mfb.expr_sculpt"
    bl_label = "Sculpt Expression"

    def execute(self, context):
        arm = _arm(context)
        why = _not_measurable(context, arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        e = _current(context)
        bare = set()
        head, mi, why = _target_head(arm, bare=bare)
        if head is not None and not _poseable(arm, _graph(arm), e.control):
            why = _unposeable(e.name)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        _end_game_preview(self, arm)
        pose = _pose_state(arm)
        _set_raw(arm, _expression_values(arm, _graph(arm), e.control))
        why = _unskinned(head, arm, f" in {e.name}", context)      # a driver can turn the skinning off there
        changed = "" if why else _modifier_changes(context, head, _dna(arm).meshes[mi], bare)
        if why or changed:
            _put_pose_state(arm, pose)
            self.report({"ERROR"}, why or f"A modifier on {head.name} changes its {changed}: turn it off")
            return {"CANCELLED"}
        co = _evaluated_coords(context, head)
        me = head.data.copy()
        if me.shape_keys:
            sculpt = bpy.data.objects.new(f"SCULPT_{e.name}", me)
            sculpt.shape_key_clear()
        else:
            sculpt = bpy.data.objects.new(f"SCULPT_{e.name}", me)
        MIO.set_positions(sculpt.data, co)
        sculpt.data.update()
        sculpt.matrix_world = head.matrix_world      # over the head: Apply Sculpt reads it in world space
        sculpt[SCULPT_WORLD] = True
        sculpt["mfb_sculpt_for"] = e.control
        sculpt[EXPRESSION_PROP] = e.name             # the control's number can change with the DNA, its name not
        sculpt[G.SCULPT_RIG] = _arm(context)
        context.scene.collection.objects.link(sculpt)
        head.hide_set(True)
        _warn_unchecked(self, bare)
        return {"FINISHED"}


def _skin_linear(arm, dna, mesh_index, space):
    d = dna.definition
    m = dna.meshes[mesh_index]
    lin = np.tile(np.eye(3), (len(d.joint_names), 1, 1))
    for j, name in enumerate(d.joint_names):
        pb = arm.pose.bones.get(name)
        if pb:
            lin[j] = np.array((pb.matrix @ pb.bone.matrix_local.inverted()).to_3x3())
    return X.skinning_linear(m.skin_weights, m.skin_joints, lin)


def _pick_sculpt(context, arm, graph=None) -> tuple[bpy.types.Object | None, str]:
    """The sculpt mesh Apply Sculpt uses for this character, or None and why. Only sculpt meshes made for this
    armature count (one made before sculpts recorded their armature only when the file has no other head rig).
    Of several: the active object, else the one made for the selected expression."""
    mine = G.sculpts(arm, context.scene.objects)
    if not mine:
        return None, f"No sculpt mesh for {arm.name}: make one with Sculpt Expression"
    if len(mine) == 1:
        return mine[0], ""
    if context.active_object in mine:
        return context.active_object, ""
    e = _current(context)
    graph = graph if graph is not None else _graph(arm)
    match = [o for o in mine if e is not None and _sculpt_control(o, graph) == e.control]
    if len(match) == 1:
        return match[0], ""
    return None, (f"{arm.name} has {len(mine)} sculpt meshes: make the one to apply the active object, "
                  f"or select its expression")


class MFB_OT_expr_apply_sculpt(_ExprOp):
    """Turn the sculpt mesh into the expression's shape (corrective blend shape), with propagation"""
    bl_idname = "mfb.expr_apply_sculpt"
    bl_label = "Apply Sculpt"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        sculpt, why = _pick_sculpt(context, arm)
        if sculpt is None:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        bare = set()
        head, mi, why = _target_head(arm, bare=bare)
        if head is not None and len(sculpt.data.vertices) != len(head.data.vertices):
            why = (f"{sculpt.name} has {len(sculpt.data.vertices)} vertices, the head of {arm.name} "
                   f"{len(head.data.vertices)}: it was made from another head")
        elif head is not None and _reordered(sculpt.name, _dna(arm).meshes[mi], _edges(sculpt.data), bare):
            why = (f"The faces of {sculpt.name} suggest another vertex order than the head of {arm.name}: make a new "
                   f"sculpt mesh with Sculpt Expression")
        why = why or _not_measurable(context, arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        control = _sculpt_control(sculpt, _graph(arm))
        if control is None:
            self.report({"ERROR"}, f"{sculpt.name} was made for an expression {arm.name} doesn't have, or its name "
                                   f"may be cut from several: set its {EXPRESSION_PROP} property to the full name")
            return {"CANCELLED"}
        _end_game_preview(self, arm)
        target = _sculpt_world(sculpt, head, MIO.positions(sculpt.data), arm)
        name = _graph(arm)[control].name
        try:
            _apply_and_commit(context, arm, [control], {control: target},
                              lambda done, changed: f"Applied sculpt to {name}; propagated to {len(changed)} "
                                                    f"correctives", bare=bare)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _warn_unchecked(self, bare)
        if not st.keep_sculpt:
            bpy.data.objects.remove(sculpt)
        head.hide_set(False)
        return {"FINISHED"}


class _Refused(Exception):
    """A shape that can't be applied; nothing was changed."""


def _world(obj, local: np.ndarray) -> np.ndarray:
    """An object's points (in its own space) in world space."""
    m = obj.matrix_world
    return np.asarray(local, np.float64) @ np.array(m.to_3x3()).T + np.array(m.translation)


def _local(obj, world: np.ndarray) -> np.ndarray:
    """World-space points in an object's own space."""
    m = obj.matrix_world
    return (np.asarray(world, np.float64) - np.array(m.translation)) @ np.linalg.inv(np.array(m.to_3x3())).T


def _not_measurable(context, arm) -> str:
    """Why a shape can't be measured on this head now, or "". Shapes are taken against the head RigLogic poses at
    LOD 0: not while the Pose Editor holds the head still, nor with the Face Rig at a lower LOD. The expression list
    must be this head's: picking another Head Rig doesn't refresh it, and another DNA numbers its controls its own
    way."""
    graph = _graph(arm)
    st = _st(context)
    if len(st.expressions) != len(graph) or any(
            e.control not in graph or graph[e.control].name != e.name for e in st.expressions):
        return f"The expression list isn't {arm.name}'s: click Refresh"
    if arm.get(rig.PROP_EDITING) == "head":
        return "Finish editing the pose in the Pose Editor first"
    if int(arm.get(rig.PROP_LOD, 0)):
        return f"Set the Face Rig LOD of {arm.name} to 0 first: shapes are measured at LOD 0"
    return ""


def _target_head(arm, shapes: bool = True, bare: set | None = None, joints: bool = True):
    """(head LOD 0 mesh, its mesh index, "") or (None, -1, why) when shapes can't be written to it: no assembled
    head, several (a duplicated head), one whose vertex count or order isn't the DNA's any more, or, for expression
    `shapes`, one lacking shape keys for the DNA's blend shapes (assembled without Blend Shapes: its posed face would
    leave them out) or, unless `joints` is off, one its joints don't move as its DNA skins it (_unskinned: the face
    measured would leave their movement out, while the correction takes it off). `bare`: see _reordered."""
    heads = _head_meshes(arm)
    if not heads:
        return None, -1, f"{arm.name} has no assembled LOD 0 head mesh"
    if len(heads) > 1:
        return None, -1, (f"{arm.name} has {len(heads)} LOD 0 head meshes ({', '.join(o.name for o in heads)}): "
                          f"delete the copies, or unparent them from the armature")
    head = heads[0]
    mi = int(head["mfb_mesh_index"])
    dna = _dna(arm)
    n = len(dna.meshes[mi].positions)
    if len(head.data.vertices) != n:
        return None, -1, (f"{head.name} has {len(head.data.vertices)} vertices and its DNA mesh {n}: its topology "
                          f"was changed. Assemble the head again")
    if _reordered(head.name, dna.meshes[mi], _edges(head.data), bare):
        return None, -1, (f"The faces of {head.name} suggest another vertex order than its DNA mesh: assemble the head "
                          f"again")
    if not shapes:
        return head, mi, ""
    keyed = set(_key_channels(head, dna))
    missing = {t.channel for t in dna.meshes[mi].blend_shapes if t.channel not in keyed}
    if missing:
        return None, -1, (f"{head.name} has no shape key for {len(missing)} of its DNA's blend shapes: assemble the "
                          f"head again with Blend Shapes on")
    why = _unskinned(head, arm) if joints else ""
    if why:
        return None, -1, why
    return head, mi, ""


def _unskinned(head, arm, where: str = "", context=None) -> str:
    """Why the head's joints don't move it in the viewport as the DNA skins it (one Armature modifier, on `arm`,
    linear by its vertex groups and nothing else), or "": shapes are measured on the head that modifier poses, and
    the corrections assume it. `where`: the pose it is asked in, for the message (" in mouthCornerPullR"). With
    `context`, the modifiers are read as the view layer evaluates them in the pose now, drivers included."""
    obj = head.evaluated_get(context.evaluated_depsgraph_get()) if context is not None else head
    mods = [m for m in obj.modifiers if m.type == "ARMATURE" and m.show_viewport]
    fix = f"{head.name} doesn't follow the joints of {arm.name}{where} as its DNA skins it"
    if not mods:
        return f"{fix}: turn on its Armature modifier in the viewport"
    if len(mods) > 1:
        return f"{fix}: {len(mods)} Armature modifiers are on in the viewport, keep the one on {arm.name} only"
    m = mods[0]
    if m.object is None or m.object.original != arm:
        return f"{fix}: its Armature modifier deforms it by {m.object.name if m.object else 'no object'}"
    uses = [label for on, label in ((m.use_deform_preserve_volume, "Preserve Volume"),
                                    (m.use_bone_envelopes, "Bone Envelopes"),
                                    (not m.use_vertex_groups, "Vertex Groups off"),
                                    (m.use_multi_modifier, "Multi Modifier"),
                                    (bool(m.vertex_group), f"the vertex group {m.vertex_group} as a mask")) if on]
    if uses:
        return f"{fix}: its Armature modifier uses {', '.join(uses)}; turn that off"
    return ""


def _key_channels(head, dna) -> list[int]:
    """The DNA channel of each of the head's shape keys (-1: none), matched as rig.key_map does."""
    recorded = dict(head.get("mfb_shape_channels", {}))
    lookup = {n: i for i, n in enumerate(dna.definition.blend_shape_channel_names)}
    return [recorded.get(k.name, lookup.get(k.name, -1))
            for k in (head.data.shape_keys.key_blocks if head.data.shape_keys else [])]


AS_DNA_MM = 0.01            # the head evaluated this far from what its DNA moves (mm) moves by something else too


def _dna_points(context, arm, dna, head, mi: int) -> np.ndarray:
    """The head's points (its own space) as its DNA moves them in the pose now: its basis plus the DNA's blend shapes
    at the values the rig gave their shape keys, skinned linearly by the DNA's weights on the posed joints, as one
    Armature modifier does. What the keys hold, muted keys, a key's vertex group, Shape Key Lock and every other
    modifier are left out."""
    dg = context.evaluated_depsgraph_get()
    co = MIO.basis_positions(head.data, np.float64)
    keys = head.data.shape_keys
    if keys is not None:
        space = _space(arm, dna)
        for kb, ch in zip(keys.key_blocks, _key_channels(head, dna)):
            if ch >= 0 and kb != keys.reference_key and kb.value != 0.0:
                co += kb.value * _to_blender(space, X.target_delta(dna, mi, ch))
    names = dna.definition.joint_names
    rig_ev = arm.evaluated_get(dg)
    move = np.tile(np.eye(4), (len(names), 1, 1))           # each joint's pose from its rest, in the armature's space
    for j, name in enumerate(names):
        pb = rig_ev.pose.bones.get(name)
        if pb is not None:
            move[j] = np.array(pb.matrix @ pb.bone.matrix_local.inverted())
    to_rig = np.array(rig_ev.matrix_world.inverted() @ head.evaluated_get(dg).matrix_world)
    move = np.linalg.inv(to_rig) @ move @ to_rig           # in the head's own space
    m = dna.meshes[mi]
    counts = np.fromiter((len(w) for w in m.skin_weights), np.intp, len(m.skin_weights))
    k = int(counts.max(initial=0))
    weights, joints = np.zeros((len(counts), k)), np.zeros((len(counts), k), np.intp)
    if k:
        rows = np.repeat(np.arange(len(counts)), counts)
        cols = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
        weights[rows, cols] = np.concatenate([np.asarray(w, np.float64) for w in m.skin_weights])
        joints[rows, cols] = np.concatenate([np.asarray(j, np.intp) for j in m.skin_joints])
    total = weights.sum(1)
    blend = np.einsum("pk,pkij->pij", weights, move[joints][:, :, :3, :])
    skinned = total > 1e-9                                   # the Armature modifier divides by the total weight
    blend[skinned] /= total[skinned, None, None]
    blend[~skinned] = np.eye(4)[:3]
    return np.einsum("pij,pj->pi", blend[:, :, :3], co) + blend[:, :, 3]


def _not_as_dna(context, arm, dna, head, mi: int, posed: np.ndarray, what: str) -> str:
    """Why the head, evaluated as `posed` (its own space) in pose `what`, doesn't move as its DNA does (_dna_points),
    or "": Mirror copies that movement and undoes only the skinning, so anything else moving the head would be copied
    into the shapes. Names what it can: a modifier on in the pose (a driver turns it back on), Shape Key Lock, a
    muted DNA shape key or one with a vertex group."""
    gap = float(np.abs(np.asarray(posed, np.float64) - _dna_points(context, arm, dna, head, mi)).max())
    gap *= _mm_per_unit(arm, dna)
    if gap <= AS_DNA_MM:
        return ""
    ev = head.evaluated_get(context.evaluated_depsgraph_get())
    on = [m.name for m in ev.modifiers if m.type != "ARMATURE" and m.show_viewport]
    keys = head.data.shape_keys.key_blocks if head.data.shape_keys else []
    used = [kb for kb, ch in zip(keys, _key_channels(head, dna)) if ch >= 0 and kb.value != 0.0]
    if on:
        why = (f"its modifier {', '.join(on)} is on there: a driver turns it on, so Mirror can't turn it off. "
               f"Remove the driver or the modifier")
    elif ev.show_only_shape_key:
        why = "its Shape Key Lock is on: turn it off in its Shape Keys"
    elif muted := [kb.name for kb in used if kb.mute]:
        why = f"its shape key {muted[0]} is muted: unmute it"
    elif grouped := [kb.name for kb in used if kb.vertex_group]:
        why = f"its shape key {grouped[0]} has a vertex group: clear it"
    else:
        why = ("its vertex weights or shape keys, or a driver on them, aren't the DNA's: undo that change, or "
               "assemble the head again")
    return f"{head.name} doesn't move as its DNA does in {what} ({gap:.2f} mm off): {why}"


def _unposeable(name: str) -> str:
    return f"{name} can't be posed from raw controls: a pose of the joints or another corrective drives it"


def _poseable(arm, graph, control: int) -> bool:
    """Whether raw attributes can pose the expression (no RBF pose or ML control among its inputs)."""
    return X.raw_inputs(graph, control, len(_dna(arm).definition.raw_control_names)) is not None


def _apply_shape(context, arm, control: int, target: np.ndarray, locked=frozenset(),
                 journal: _KeyJournal | None = None, bare: set | None = None, as_dna: bool = False,
                 joint_delta: dict | None = None) -> list[int]:
    """Make `target` (world-space points of the head's LOD 0 mesh, in its vertex order) the shape of expression
    `control`: the corrective delta against the head posed in it goes into its channel, propagation (the editor's
    mode, strength and locks, plus `locked`) into the correctives downstream, and both into the head's shape keys
    (recorded in `journal`). Returns the correctives propagation changed. The game LOD preview must be off. Raises
    _Refused, before changing anything, when raw attributes can't pose the expression, its joints don't skin the head
    in that pose (_unskinned: a driver can turn the Armature modifier off there) or the head posed in it doesn't have
    the target's vertex count, or its order. With `as_dna` (Mirror, whose target is a measured movement), also when
    the head posed in it doesn't move as its DNA does (_not_as_dna). `joint_delta`: what was just changed in the joints
    the expression moves; propagation takes it out of the correctives with the shape."""
    st = _st(context)
    dna = _dna(arm)
    graph = X.expression_graph(dna)
    head, mi, why = _target_head(arm)
    if head is None:
        raise _Refused(why)
    if not _poseable(arm, graph, control):
        raise _Refused(_unposeable(graph[control].name))
    space = _space(arm, dna)
    _set_raw(arm, _expression_values(arm, graph, control))
    why = _unskinned(head, arm, f" in {graph[control].name}", context)
    if why:
        raise _Refused(why)
    posed = _evaluated_coords(context, head)
    if len(posed) != len(target):
        raise _Refused(f"{head.name} has {len(posed)} vertices in {graph[control].name}, the shape {len(target)}: "
                       f"a modifier on the head changes its vertex count")
    if _modifier_changes(context, head, dna.meshes[mi], bare):
        raise _Refused(f"A modifier on {head.name} changes its vertex order in {graph[control].name}: turn it off")
    why = _not_as_dna(context, arm, dna, head, mi, posed, graph[control].name) if as_dna else ""
    if why:
        raise _Refused(why)
    rest_b = X.corrective_delta(_local(head, target) - posed, _skin_linear(arm, dna, mi, space))
    rest_dna = _to_dna(space, rest_b)
    ch = X.ensure_channel(dna, control, graph[control].name)
    X.set_target_delta(dna, mi, ch, X.target_delta(dna, mi, ch) + rest_dna)
    locked = {e.control for e in st.expressions if e.locked} | set(locked)
    changed = X.propagate(dna, graph, control, mi, rest_dna, mode=st.propagation, strength=st.strength,
                          locked=locked, joint_delta=joint_delta)
    basis = _basis_coords(head)
    names = dna.definition.blend_shape_channel_names
    for c in [control, *changed]:
        for cch in X.channels_for(dna, c):
            _update_shape_key(head, names[cch], basis, _to_blender(space, X.target_delta(dna, mi, cch)), cch,
                              journal)
    return changed


def _mesh_shape(context, obj, arm, shapes: bool = True, bare: set | None = None) -> tuple[np.ndarray | None, str]:
    """A mesh's points as it shows them (modifiers and shape keys applied; in a collection excluded from the view
    layer, without modifiers), in world space, to apply to the head of `arm`; or None and why it can't be. `bare`:
    see _reordered."""
    head, mi, why = _target_head(arm, shapes, bare)
    if head is None:
        return None, why
    if obj is None or obj.type != "MESH":
        return None, "Pick a mesh object"
    if obj == head or obj.data == head.data or G.PROP_BUILT in obj:
        return None, f"{obj.name} is {arm.name}'s own head: pick a copy or another mesh"
    co = _evaluated_coords(context, obj)
    n = len(head.data.vertices)
    if len(co) != n:
        return None, (f"{obj.name} has {len(co)} vertices, the head of {arm.name} {n}: "
                      f"it needs the head's LOD 0 topology, in the same vertex order"
                      + ("" if shapes else ". For a head of another topology, pick Any Topology"))
    if _reordered(obj.name, _dna(arm).meshes[mi], _evaluated_topology(context, obj)[1], bare):
        return None, (f"The faces of {obj.name} suggest another vertex order than the head of {arm.name}: start again "
                      f"from a copy of the head, and keep its vertex order"
                      + ("" if shapes else ", or pick Any Topology"))
    return _sculpt_world(obj, head, co, arm), ""


def _sculpt_world(obj, head, co: np.ndarray, arm) -> np.ndarray:
    """A mesh's points (in its own space) in world space. A sculpt mesh of this armature made before sculpts stood
    over the head (no SCULPT_WORLD mark) holds, once its own transform is applied, the head's own coordinates: those
    go through the head's transform too, as Apply Sculpt always read them. Any other mesh, another character's
    sculpt included, is read as it shows."""
    world = _world(obj, co)
    if "mfb_sculpt_for" not in obj or obj.get(SCULPT_WORLD) or obj not in G.sculpts(arm, [obj]):
        return world
    return _world(head, world)


SCULPT_PREFIX = "SCULPT_"
SCULPT_WORLD = "mfb_sculpt_world"     # on a sculpt mesh: it stands over the head, read in world space
EXPRESSION_PROP = "mfb_expression"      # on a mesh: the full name of the expression it is a shape of
NAME_BYTES = 63                         # Blender 4.x cuts object names to 63 bytes


def _expression_name(obj_name: str) -> str:
    """The expression an object is named for: `<expression>` or `SCULPT_<expression>`, with or without Blender's
    `.001` suffix."""
    name = re.sub(r"\.\d{3}$", "", obj_name)
    return name[len(SCULPT_PREFIX):] if name.startswith(SCULPT_PREFIX) else name


def _sculpt_control(obj, graph) -> int | None:
    """The control a sculpt mesh was made for, in `graph`: by its expression's full name (EXPRESSION_PROP), which
    stays when the DNA numbers its controls anew. A sculpt made before sculpts recorded the name: the expressions its
    object name (SCULPT_<expression>) can be, as _expression_of reads names (a 63-byte name may be cut): the one it
    is (its number only when that is the one), its number when the name is none; None when the name may be several
    (the number can't tell them apart once the DNA numbers its controls anew: mfb_expression must), or when it names
    nothing graph has."""
    by_name = {e.name: c for c, e in graph.items()}
    full = obj.get(EXPRESSION_PROP)
    if isinstance(full, str) and full:
        return by_name.get(full)
    c = int(obj["mfb_sculpt_for"])
    name = _expression_name(obj.name)
    if len(obj.name.encode()) == NAME_BYTES:
        hits = [n for n in by_name if n.startswith(name)]
    else:
        hits = [name] if name in by_name else []
    if len(hits) == 1:
        return by_name[hits[0]]
    if not hits and c in graph:
        return c
    return None


def _expression_of(obj, by_name: dict[str, int], arm) -> tuple[int | None, str]:
    """The expression a mesh is a shape of: its `mfb_expression` property (the full name), else the expression a
    sculpt mesh of this armature was made for, else its name. A name of 63 bytes may have been cut (Blender 4.x keeps
    63): it matches the one expression whose name starts with it, its own included, and several are reported.
    Returns (control, "") or (None, why); why is the object's name alone when its name is no expression."""
    full = obj.get(EXPRESSION_PROP)
    if isinstance(full, str) and full:
        c = by_name.get(full)
        return (c, "") if c is not None else (None, f"{obj.name}: its {EXPRESSION_PROP} {full} is no expression")
    if "mfb_sculpt_for" in obj and obj.get(G.SCULPT_RIG) == arm:
        c = _sculpt_control(obj, _graph(arm))
        if c is not None:
            return c, ""
    name = _expression_name(obj.name)
    if len(obj.name.encode()) == NAME_BYTES:            # perhaps cut, with or without a .001 ending
        hits = sorted(n for n in by_name if n.startswith(name))
        if len(hits) > 1:
            return None, (f"{obj.name} may be cut from {len(hits)} expression names: set its {EXPRESSION_PROP} "
                          f"property to the full name")
        if hits:
            return by_name[hits[0]], ""
    if name in by_name:
        return by_name[name], ""
    return None, obj.name


def _pose_state(arm) -> tuple:
    """The face's drive mode, its raw attribute values (None for one it doesn't have) and what the character shows: its
    bones (posing the face runs the body rig too), the head meshes' shape weights and the wrinkle values. To put back
    with _put_pose_state."""
    rt, pbs = rig.runtime(arm, "head"), arm.pose.bones
    root = pbs.get(rig.FACE_ROOT)
    values = {a: root.get(a) for a in rt.raw_attrs if "_q" not in a}
    bones = {pb.name: rig.pose_transforms(pb) for pb in pbs}
    meshes = [(o, {k.name: k.value for k in o.data.shape_keys.key_blocks} if o.data.shape_keys else {},
               rig.map_values(o, [f"wm_{a}" for a in rt.map_attrs])) for o in rig.face_meshes(arm)]
    return arm.get(rig.PROP_DRIVE), values, (bones, meshes, rig.face_maps(arm, rt))


def _put_pose_state(arm, state) -> None:
    """Give the character back what _pose_state read. What it showed is written too: the rigs don't always give it
    again from their inputs (in Face Board mode without a face board, the face's doesn't run; a bone they drive may
    have been adjusted by hand)."""
    drive, values, (bones, meshes, maps) = state
    root = arm.pose.bones.get(rig.FACE_ROOT)
    for a, v in values.items():
        if v is not None:
            root[a] = v
        elif a in root:
            del root[a]
    if drive is None:
        arm.pop(rig.PROP_DRIVE, None)
    else:
        arm[rig.PROP_DRIVE] = drive
    rig.runtime(arm, "head").last_key = None        # if the rig doesn't run now, the pose it last wrote is gone
    rig.update_rig(arm, force=True)
    for name, transforms in bones.items():
        rig.set_pose_transforms(arm.pose.bones[name], transforms)
    for o, weights, wrinkles in meshes:
        for k in o.data.shape_keys.key_blocks if o.data.shape_keys else []:
            if k.name in weights:
                k.value = weights[k.name]
        rig.set_map_values(o, wrinkles)
    rig.set_face_maps(arm, maps)
    bpy.context.view_layer.update()


def _undo(steps) -> None:
    """Run every step given (a falsy one is skipped), even when one fails; raise the first error after the last."""
    first = None
    for step in steps:
        if not step:
            continue
        try:
            step()
        except BaseException as exc:            # noqa: B036 - the others still run
            first = first or exc
    if first is not None:
        raise first


def _record_layer(context, arm, before, after, done, changed) -> None:
    """Keep a saved edit as a layer to switch off, fade or remove later. The edit stands if that fails: say so."""
    from . import edit_layers
    try:
        edit_layers.record(arm, before, after, done, sorted(changed - set(done)))
    except Exception as exc:                        # noqa: BLE001 - only the layer is missing
        print(f"[mfb] no edit layer recorded: {exc!r}")
        _st(context).status += f" (no edit layer was recorded for it: {exc})"


def _apply_and_commit(context, arm, todo: list[int], targets: dict[int, np.ndarray], message, pose=None,
                      bare: set | None = None, as_dna: bool = False, before=None) -> None:
    """Apply each target shape (world-space points) to its expression in `todo`'s order, then write the working
    copy with message(done, changed). All or nothing: if anything fails, writing included, the head's shape keys,
    the working DNA, the live rig and the face's pose and drive mode (`pose`, from _pose_state, else as they are
    now) are given back, and the error raised. `bare`: see _reordered; `as_dna`: see _apply_shape. `before(dna, c)`
    changes the working DNA for expression c just before its shape is taken (Transfer's joints): the shape then
    makes up what that change doesn't move, and the change is given back with the rest."""
    dna = _dna(arm)
    head = _head_mesh(arm)
    pose = pose or _pose_state(arm)
    backup = journal = None
    done, changed, saved, missed = [], set(), pose_ui.commits, {}
    try:
        backup, journal = copy.deepcopy(dna), _KeyJournal(head)
        graph = X.expression_graph(dna)
        for c in todo:
            joints = None
            if before is not None:
                joints = E.joint_column(dna, c)
                before(dna, c)
                joints = X.joint_change(joints, E.joint_column(dna, c))
                rig.run_from(arm, "head", dna)      # its shape is taken against the head this change poses
            n = len(_keep_overlaps(arm, c, _st(context), locked=set(done)))
            if n:
                missed[graph[c].name] = n
            changed.update(_apply_shape(context, arm, c, targets[c], locked=set(done), journal=journal, bare=bare,
                                        as_dna=as_dna, joint_delta=joints))
            done.append(c)
            rig.run_from(arm, "head", dna)          # the next shape is taken against this one's head
        rig.forget(arm, "head")
        ex_commit(context, message(done, changed - set(done)) + _overlap_note(missed))
    except BaseException as exc:
        if pose_ui.commits != saved:                # the working copy has the edit: keep it everywhere
            _record_layer(context, arm, backup, dna, done, changed)
            raise RuntimeError(f"The shapes were saved to the working copy, then this failed: {exc!r}") from exc
        _undo([journal and journal.restore,
               backup and (lambda: pose_ui.replace_dna(arm, "head", backup)),
               lambda: rig.forget(arm, "head"),
               lambda: _put_pose_state(arm, pose)])
        raise
    _record_layer(context, arm, backup, dna, done, changed)


class MFB_OT_expr_apply_mesh(_ExprOp):
    """Make the picked mesh the selected expression's shape, as Apply Sculpt does with a sculpt mesh. It needs the
    head's LOD 0 vertex count and order, and is read as it shows, in world space"""
    bl_idname = "mfb.expr_apply_mesh"
    bl_label = "Apply From Mesh"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        e = _current(context)
        if e is None:
            self.report({"ERROR"}, "Select an expression in the list")
            return {"CANCELLED"}
        why, bare = _not_measurable(context, arm), set()
        target, why = (None, why) if why else _mesh_shape(context, st.source_mesh, arm, bare=bare)
        if target is None:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        _end_game_preview(self, arm)
        source = st.source_mesh.name
        try:
            _apply_and_commit(context, arm, [e.control], {e.control: target},
                              lambda done, changed: f"Applied {source} to {e.name}; propagated to {len(changed)} "
                                                    f"correctives", bare=bare)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _warn_unchecked(self, bare)
        return {"FINISHED"}


_mirror_tables: dict = {}       # the topology's key (_topology_key): its left/right vertex table
_mirror_misses: dict = {}       # (the topology's key, the positions' digest): why that head gives none


def _digest(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _topology_key(m) -> str:
    """The mesh's indexed topology: its faces' corners and sizes, and its layout-to-position mapping."""
    corners = np.concatenate([np.asarray(f, np.int64) for f in m.faces]) if m.faces else np.zeros(0, np.int64)
    sizes = np.array([len(f) for f in m.faces], np.int64)
    return _digest(np.array([len(m.positions)], np.int64), sizes, corners, np.asarray(m.layout_positions, np.int64))


def _mirror_table(dna, mi: int) -> np.ndarray:
    """The left/right vertex table of the head's LOD 0 mesh (core.mirror.topology_mirror), built once per topology:
    the faces and the layout-to-position mapping, not the mesh's name or counts. Raises _Refused when its faces give
    none; that is kept per topology and positions (which pick where the search starts), so another head isn't refused
    for it."""
    m = dna.meshes[mi]
    key = _topology_key(m)
    if key in _mirror_tables:
        return _mirror_tables[key]
    miss = (key, _digest(np.asarray(m.positions, np.float32)))
    if miss not in _mirror_misses:
        try:
            _mirror_tables[key] = M.topology_mirror(m.faces, m.layout_positions, m.positions)
            return _mirror_tables[key]
        except ValueError as exc:
            _mirror_misses[miss] = f"Can't mirror {dna.definition.mesh_names[mi]}: {exc}"
    raise _Refused(_mirror_misses[miss])


AT_REST_MM = 0.01           # the face at 0 this far from its rest shape (mm) is posed: a turned head or neck


def _mirror_pairs(graph, controls, direction: str) -> tuple[list[tuple[int, int]], list[str]]:
    """[(expression copied from, expression it goes to)] for Mirror: each expression or its partner, whichever is on
    the side `direction` copies from (L_TO_R: the left), to the other; an expression in the middle to itself (Make
    Symmetrical). And notes on those left out: no partner."""
    side = "L" if direction == "L_TO_R" else "R"
    pairs, notes = [], []
    for c in controls:
        p = M.partner(graph, c)
        if p is None:
            notes.append(f"{graph[c].name} has no partner on the other side")
            continue
        s = M.side_of(graph[c].name)
        src = c if p == c or s == side else p
        if p != c and M.side_of(graph[src].name) != side:
            notes.append(f"{graph[c].name} has no side")
            continue
        pair = (src, M.partner(graph, src))
        if pair not in pairs:
            pairs.append(pair)
    return pairs, notes


def _mirror_targets(context, arm, pairs: list[tuple[int, int]], bare: set | None = None) -> dict[int, np.ndarray]:
    """{target expression: the world-space shape to apply to it} for Mirror: how far the head moves from its neutral
    in the source expression (joints and shapes, as RigLogic poses it), mirrored through the left/right vertex table
    and Mirror Strength times it, on the target's neutral; for an expression in the middle, the half on the side
    copied from onto the other, whole (Make Symmetrical: Strength is for Mirror only). A corrective's inputs in the
    middle (jawOpen in mouthCornerPullL+jawOpen) are left out of the mirror and of Strength: the target moves as they
    do posed alone, plus the rest of the movement mirrored, so Strength never takes back part of the jaw, nor flips a
    lopsided one. Mirrored in the head's own space, across its side axis, which is the face's only while the face is
    at rest with every expression at 0: a turned head or neck is refused. Run inside _skinning_only, so that what is
    measured is what the DNA moves. A head the view layer doesn't evaluate is refused (its points would be its
    original mesh in every pose). Every pose measured is checked as Apply Sculpt checks its own: the joints must skin
    the head there (_unskinned), and a modifier that changes its vertex count or order is refused. The head must also
    move there exactly as its DNA does (_not_as_dna): a modifier a driver turns back on, a muted shape key... would be
    mirrored too. Leaves the face posed: the caller puts it back. `bare`: see _reordered."""
    from . import fit_report as FR
    st = _st(context)
    dna = _dna(arm)
    graph = X.expression_graph(dna)
    head, mi, why = _target_head(arm)
    if head is None:
        raise _Refused(why)
    why = FR.not_shown(context, head)
    if why:
        raise _Refused(why)
    for src, _ in pairs:
        if not _poseable(arm, graph, src):
            raise _Refused(_unposeable(graph[src].name))
    table = _mirror_table(dna, mi)

    def measure(values: dict, what: str) -> np.ndarray:
        return _measure(context, arm, dna, head, mi, values, what, bare)
    neutral = measure({}, "the neutral")
    off = _off_rest_mm(arm, dna, head, neutral)
    if off > AT_REST_MM:
        raise _Refused(f"The face of {arm.name} isn't at rest with every expression at 0 ({off:.2f} mm off): a turned "
                       f"head or neck, perhaps. Clear the pose of its head and neck bones (Pose > Clear Transform) "
                       f"and mirror again")
    axis = M.side_axis(neutral, table)
    bones = arm.data.bones
    at = _local(head, np.array([arm.matrix_world @ b.head_local for b in bones]))
    left = M.left_sign([b.name for b in bones], at, axis)
    sign = left if st.mirror_direction == "L_TO_R" else -left
    keep = M.side_mask(neutral, table, axis, sign)
    names = dna.definition.raw_control_names
    out = {}
    for src, dst in pairs:
        move = measure(_expression_values(arm, graph, src), graph[src].name) - neutral
        if src == dst:
            move = M.symmetrical_shape(move, table, axis, keep)
        else:
            inputs = X.raw_inputs(graph, src, len(names)) or () if graph[src].is_psd else ()
            middle = [c for c in inputs if c in graph and M.partner(graph, c) == c]
            still = np.zeros_like(move)
            if middle:
                still = measure({rig.raw_attr_name(names[c]): 1.0 for c in middle},
                                f"{'+'.join(graph[c].name for c in middle)}, alone") - neutral
            move = still + st.mirror_strength * M.mirrored_shape(move - still, table, axis)
        out[dst] = _world(head, neutral + move)
    return out


def _measure(context, arm, dna, head, mi: int, values: dict, what: str, bare: set | None = None) -> np.ndarray:
    """The head's points (its own space) with the face posed by raw attributes `values` (pose `what`, for the
    messages), as the view layer evaluates them, for Mirror and Transfer, which copy a measured movement. Raises
    _Refused when its joints don't skin it there (_unskinned), a modifier changes its vertex count or order, or it
    doesn't move as its DNA does (_not_as_dna). `bare`: see _reordered."""
    _set_raw(arm, values)
    unskinned = _unskinned(head, arm, f" in {what}", context)
    if unskinned:
        raise _Refused(unskinned)
    changed = _modifier_changes(context, head, dna.meshes[mi], bare)
    if changed:
        raise _Refused(f"A modifier on {head.name} changes its {changed} in {what}: turn it off")
    posed = _evaluated_coords(context, head)
    why = _not_as_dna(context, arm, dna, head, mi, posed, what)
    if why:
        raise _Refused(why)
    return posed


@contextmanager
def _skinning_only(head):
    """The head with only its Armature modifiers on in the viewport and its Shape Key Lock off, while in it: Mirror
    measures and applies what the DNA moves, its joints and shapes. The correction undoes the skinning only, so a
    modifier of the user's (Lattice, Displace, Subdivision...) left on would act on it again, and with the lock on
    the head would show no shape. Both are put back after it, whatever happened. A driver can turn a modifier back on
    in a pose: _not_as_dna refuses that head."""
    off = [m for m in head.modifiers if m.type != "ARMATURE" and m.show_viewport]
    pinned = head.show_only_shape_key
    try:
        for m in off:
            m.show_viewport = False
        head.show_only_shape_key = False
        yield
    finally:
        for m in off:
            m.show_viewport = True
        head.show_only_shape_key = pinned


def _mm_per_unit(arm, dna) -> float:
    """Millimetres in one unit of the head's own space."""
    return UNIT_TO_METRES.get(dna.descriptor.translation_unit, 0.01) / max(_space(arm, dna).s, 1e-12) * 1000


def _off_rest_mm(arm, dna, head, neutral: np.ndarray) -> float:
    """How far (mm) the head's points with every expression at 0 are from its rest shape (its basis)."""
    return float(np.abs(neutral - _basis_coords(head)).max()) * _mm_per_unit(arm, dna)


def _original_path(arm) -> str:
    """The DNA file the head was assembled from: recorded once its working copy exists (never the working copy)."""
    return bpy.path.abspath(arm.get(pose_ui.ORIGINAL_PROP.format(kind="head")) or _source_path(arm, "head"))


def _changed_expressions(arm, dna, mi: int, graph) -> list[int] | None:
    """The expressions whose shape on the head's LOD 0 mesh isn't the one in the DNA the head was assembled from, or
    None when that file can't be read (or lacks its definition, its behaviour or that mesh). Once the working copy
    exists, its original is recorded: that file is read, never the working copy in its place. What counts is what
    the shape adds at LOD 0 (X.shapes_at_lod): a channel added and emptied again is no change. A file whose blend
    shapes don't fit its mesh (a vertex past its last, deltas and vertices not paired) counts as unreadable too."""
    try:
        first = read_dna(_original_path(arm), meshes={mi})
    except (OSError, ValueError):
        return None
    if first.definition is None or first.behavior is None \
            or first.definition.raw_control_names != dna.definition.raw_control_names \
            or len(first.meshes or ()) <= mi or first.meshes[mi] is None \
            or len(first.meshes[mi].positions) != len(dna.meshes[mi].positions):
        return None
    try:
        was = X.shapes_at_lod(first, mi)
    except (IndexError, ValueError):
        return None
    now = X.shapes_at_lod(dna, mi)
    none = np.zeros((len(dna.meshes[mi].positions), 3))
    return [c for c in graph if (c in now or c in was)
            and np.abs(now.get(c, none) - was.get(c, none)).max(initial=0.0) > 1e-5]


class MFB_OT_expr_mirror(_ExprOp):
    """Copy the selected expression's shape to its partner on the other side of the face (mouthCornerPullL to
    mouthCornerPullR), or, for one in the middle such as jawOpen, one half of the face onto the other (Make
    Symmetrical). The face's movement is copied, as the joints and shapes pose it; the partner's joints stay as they
    are and its shape makes up the difference. Mirror Direction says which side is copied, Strength how much of the
    movement the other side gets (Mirror only: Make Symmetrical copies the whole half)"""
    bl_idname = "mfb.expr_mirror"
    bl_label = "Mirror"

    every: BoolProperty(name="All Changed", description="Mirror every expression whose shape differs from the DNA "
                                                        "the head was assembled from, on the side copied from",
                        options={"SKIP_SAVE"})

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        why = _not_measurable(context, arm)
        head, mi, why2 = _target_head(arm)
        why = why or why2
        e = _current(context)
        if not why and not self.every and e is None:
            why = "Select an expression in the list"
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        dna = _dna(arm)
        graph = X.expression_graph(dna)
        side = "L" if st.mirror_direction == "L_TO_R" else "R"
        if self.every:
            found = _changed_expressions(arm, dna, mi, graph)
            if found is None:
                self.report({"ERROR"}, f"Can't read the DNA {arm.name} was assembled from, to see what changed: "
                                       f"put the original file back at {_original_path(arm)}")
                return {"CANCELLED"}
            found = [c for c in found if M.side_of(graph[c].name) == side]
            if not found:
                self.report({"ERROR"}, f"No expression on the {'left' if side == 'L' else 'right'} side was changed")
                return {"CANCELLED"}
        else:
            found = [e.control]
        pairs, notes = _mirror_pairs(graph, found, st.mirror_direction)
        if not self.every and notes:
            self.report({"ERROR"}, notes[0])
            return {"CANCELLED"}
        locked = {x.control for x in st.expressions if x.locked}
        if not self.every and pairs and pairs[0][1] in locked:
            self.report({"ERROR"}, f"{graph[pairs[0][1]].name} is locked")
            return {"CANCELLED"}

        def message(done, changed):
            if len(done) == 1 and pairs[0][0] == pairs[0][1]:
                what = f"Made {graph[done[0]].name} symmetrical"
            elif len(done) == 1:
                what = f"Mirrored {graph[pairs[0][0]].name} to {graph[done[0]].name}"
            else:
                what = f"Mirrored {len(done)} expressions"
            return f"{what}; propagated to {len(changed)} correctives"
        pairs = [(s_, d) for s_, d in pairs if d not in locked and (not self.every or _poseable(arm, graph, s_))]
        skipped = len(found) - len(pairs)
        if not pairs:
            self.report({"ERROR"}, f"Nothing to mirror: the {len(found)} changed expressions have no partner, a locked "
                                   f"one, or raw controls can't pose them")
            return {"CANCELLED"}
        _end_game_preview(self, arm)                # only now: a refusal above leaves the preview on
        pose, bare = _pose_state(arm), set()
        with _skinning_only(head):                  # measured and applied as the DNA moves the head
            try:
                targets = _mirror_targets(context, arm, pairs, bare)
            except BaseException as exc:            # the face goes back to its pose, whatever failed
                _put_pose_state(arm, pose)
                if not isinstance(exc, _Refused):
                    raise
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            todo = X.apply_order(graph, list(targets), len(dna.definition.raw_control_names))
            try:
                _apply_and_commit(context, arm, todo, targets, message, pose=pose, bare=bare, as_dna=True)
            except _Refused as exc:                 # _apply_and_commit gave everything back
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        _warn_unchecked(self, bare)
        if self.every and skipped > 0:
            self.report({"WARNING"}, f"{skipped} left out: no partner, a locked partner, or raw controls can't pose "
                                     f"them")
        return {"FINISHED"}


def _collection_meshes(context, arm, coll, graph) -> tuple[dict[int, list], list[str]]:
    """({control: the meshes of `coll` named for it}, notes on the meshes left out) for Apply Collection: locked
    expressions, ones raw controls can't pose and meshes named for no expression are left out."""
    st = _st(context)
    by_name = {e.name: c for c, e in graph.items()}
    locked = {e.control for e in st.expressions if e.locked}
    found: dict[int, list[bpy.types.Object]] = {}
    unmatched, unclear, skipped, unposeable = [], [], set(), set()
    for obj in coll.all_objects:
        if obj.type != "MESH":
            continue
        c, why = _expression_of(obj, by_name, arm)
        if c is None:
            (unclear if why != obj.name else unmatched).append(why)
        elif c in locked:
            skipped.add(graph[c].name)
        elif not _poseable(arm, graph, c):
            unposeable.add(graph[c].name)
        else:
            found.setdefault(c, []).append(obj)
    notes = []
    if skipped:
        notes.append(f"locked, skipped: {', '.join(sorted(skipped))}")
    if unposeable:
        notes.append(f"posed by the joints or by another corrective, which raw controls can't set, skipped: "
                     f"{', '.join(sorted(unposeable))}")
    if unmatched:
        notes.append(f"named for no expression: {', '.join(sorted(unmatched))}")
    notes.extend(unclear)
    return found, notes


def _twice(found: dict[int, list], graph) -> str:
    """Why Apply Collection refuses `found` (_collection_meshes): several meshes for one expression; "" if not."""
    twice = {graph[c].name: [o.name for o in objs] for c, objs in found.items() if len(objs) > 1}
    return ("Several meshes for one expression: " + "; ".join(f"{n} ({', '.join(objs)})"
                                                             for n, objs in sorted(twice.items()))) if twice else ""


class MFB_OT_expr_apply_collection(_ExprOp):
    """Apply every mesh of the picked collection as the shape of the expression it is named for (<expression> or
    SCULPT_<expression>), each expression before the correctives that fire in its pose. Locked expressions are
    skipped. Nothing changes unless every mesh can be applied"""
    bl_idname = "mfb.expr_apply_collection"
    bl_label = "Apply Collection"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        coll = st.source_collection
        if coll is None:
            self.report({"ERROR"}, "Pick a collection of meshes")
            return {"CANCELLED"}
        why = _not_measurable(context, arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        graph = _graph(arm)
        found, notes = _collection_meshes(context, arm, coll, graph)

        def refuse(message: str):
            self.report({"ERROR"}, ". ".join([message, *notes]))
            return {"CANCELLED"}

        twice = _twice(found, graph)
        if twice:
            return refuse(twice + ", nothing applied")
        if not found:
            return refuse(f"No mesh in {coll.name} can be applied")
        todo = X.apply_order(graph, list(found), len(_dna(arm).definition.raw_control_names))
        targets, bad, bare = {}, [], set()
        for c in todo:
            targets[c], why = _mesh_shape(context, found[c][0], arm, bare=bare)
            if targets[c] is None:
                bad.append(why)
        if bad:
            return refuse("Nothing applied: " + "; ".join(bad))
        _end_game_preview(self, arm)
        head = _head_mesh(arm)
        pose = _pose_state(arm)
        try:
            mesh = _dna(arm).meshes[int(head["mfb_mesh_index"])]
            for c in todo:                              # a modifier whose vertex count or order depends on the pose
                _set_raw(arm, _expression_values(arm, graph, c))
                changed = _modifier_changes(context, head, mesh, bare)
                if changed:
                    _put_pose_state(arm, pose)
                    return refuse(f"A modifier on {head.name} changes its {changed} in {graph[c].name}: turn it off. "
                                  f"Nothing applied")
        except BaseException:
            _put_pose_state(arm, pose)
            raise
        try:
            _apply_and_commit(context, arm, todo, targets, lambda done, changed: ". ".join(
                [f"Applied {len(done)} meshes from {coll.name}; propagated to {len(changed)} correctives", *notes]),
                pose, bare)
        except _Refused as exc:
            return refuse(f"{exc}. Nothing applied")
        for note in notes:
            self.report({"WARNING"}, note)
        _warn_unchecked(self, bare)
        return {"FINISHED"}


class MFB_OT_expr_previews(_ExprOp):
    """Create preview meshes of the selected expression's downstream correctives"""
    bl_idname = "mfb.expr_previews"
    bl_label = "Preview Downstream"
    unlocked_only: BoolProperty(default=False)
    selected_only: BoolProperty(default=True)

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        _end_game_preview(self, arm)
        graph = _graph(arm)
        head = _head_mesh(arm)
        e = _current(context)
        targets = X.downstream(graph, e.control)
        if self.unlocked_only:
            locked = {x.control for x in st.expressions if x.locked}
            targets = [t for t in targets if t not in locked]
        coll = bpy.data.collections.get("MFB_Previews") or bpy.data.collections.new("MFB_Previews")
        if coll.name not in context.scene.collection.children:
            context.scene.collection.children.link(coll)
        # side by side next to the head, a head's width and a sixth apart: 0.35 m for a MetaHuman head, in the
        # character's own units (one assembled in centimetres is 100 times as large) and where it stands
        step = 7 / 6 * float(np.ptp(_world(head, _basis_coords(head))[:, 0]))
        for k, c in enumerate(targets[:24]):
            _set_raw(arm, _expression_values(arm, graph, c))
            co = _evaluated_coords(context, head)
            me = bpy.data.meshes.new(f"PREVIEW_{graph[c].name}")
            me.from_pydata(co.tolist(), [], [tuple(p.vertices) for p in head.data.polygons])
            ob = bpy.data.objects.new(me.name, me)
            ob.matrix_world = head.matrix_world     # the points are the head's own
            ob.location.x += step * (k + 1)
            coll.objects.link(ob)
        _set_raw(arm, {})
        st.status = f"Made {min(len(targets), 24)} preview meshes"
        return {"FINISHED"}


class MFB_OT_expr_delete_previews(bpy.types.Operator):
    """Delete the preview meshes"""
    bl_idname = "mfb.expr_delete_previews"
    bl_label = "Delete Previews"

    def execute(self, context):
        coll = bpy.data.collections.get("MFB_Previews")
        if coll:
            for o in list(coll.objects):
                bpy.data.objects.remove(o)
            bpy.data.collections.remove(coll)
        return {"FINISHED"}


class MFB_OT_expr_branch(_ExprOp):
    """Mark the selected expression's upstream and/or downstream expressions"""
    bl_idname = "mfb.expr_branch"
    bl_label = "Select Branch"
    direction: EnumProperty(items=(("UP", "Upstream", ""), ("DOWN", "Downstream", ""), ("BOTH", "Both", "")))

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        graph = _graph(arm)
        e = _current(context)
        marked = {e.control}
        if self.direction in ("UP", "BOTH"):
            marked |= set(X.upstream(graph, e.control))
        if self.direction in ("DOWN", "BOTH"):
            marked |= set(X.downstream(graph, e.control))
        for item in st.expressions:
            item.marked = item.control in marked
        st.status = f"{len(marked) - 1} expressions in the branch"
        return {"FINISHED"}


class MFB_OT_expr_keep_overlaps(_ExprOp):
    """List, in the Text Editor, the combined poses Keep Combinations can't keep for an expression (or for the
    expressions Apply Collection would apply): two of the correctives it changes fire there with no corrective for
    both, so the edit is taken back twice (or shows)"""
    bl_idname = "mfb.expr_keep_overlaps"
    bl_label = "List Poses Keep Combinations Can't Keep"

    control: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})       # -1: the selected expression
    collection: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})  # the picked collection's expressions

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        graph = _graph(arm)
        if self.collection:
            if st.source_collection is None:
                self.report({"ERROR"}, "Pick a collection of meshes")
                return {"CANCELLED"}
            found, notes = _collection_meshes(context, arm, st.source_collection, graph)
            if not found:
                self.report({"ERROR"}, ". ".join([f"No mesh in {st.source_collection.name} can be applied", *notes]))
                return {"CANCELLED"}
            twice = _twice(found, graph)
            if twice:
                self.report({"ERROR"}, twice + ": Apply Collection would refuse it")
                return {"CANCELLED"}
            todo = X.apply_order(graph, list(found), len(_dna(arm).definition.raw_control_names))
            subject = st.source_collection.name
        else:
            e = _current(context)
            control = self.control if self.control in graph else (e.control if e is not None else None)
            if control is None:
                self.report({"ERROR"}, "Select an expression in the list")
                return {"CANCELLED"}
            todo, subject = [control], graph[control].name
        groups = [(c, _keep_overlaps(arm, c, st, locked=set(todo[:i]))) for i, c in enumerate(todo)]
        mark = f"{arm.name}|{'collection' if self.collection else 'expression'}|{subject}"
        text = next((t for t in bpy.data.texts if t.get(REPORT_PROP) == mark), None)
        if text is None:                                    # never write over a text of the user's
            text = bpy.data.texts.new(f"Keep Combinations {subject}")
            text[REPORT_PROP] = mark
        text.clear()
        text.write(f"Keep Combinations on {arm.name} at strength {st.strength:.2f}: {subject}.\n"
                   f"Each corrective's own pose shows {1 - st.strength:+.2f} x the edit. In these poses two of the "
                   f"correctives an edit changes fire with no corrective for both (or a locked corrective doesn't "
                   f"balance smaller ones), so they show the multiple given, with every control listed at 1. At "
                   f"other weights the result can differ in size and in direction. Only combinations of two "
                   f"correctives are checked; with more of them at once a pose can be further off.\n")
        for c, over in groups:
            if self.collection:
                text.write(f"\nAn edit of {graph[c].name}: {len(over)} poses\n")
            for pose, left in over:
                text.write(f"{left:+.2f} x  {X.pose_name(graph, pose)}\n")
        n = sum(len(over) for _, over in groups)
        st.status = f"{n} poses Keep Combinations can't keep for {subject}: see the text {text.name}"
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_expr_lock(_ExprOp):
    """Lock or unlock the selected expression (propagation skips locked ones)"""
    bl_idname = "mfb.expr_lock"
    bl_label = "Toggle Lock"

    def execute(self, context):
        e = _current(context)
        e.locked = not e.locked
        return {"FINISHED"}


class MFB_OT_expr_apply_neutral(_ExprOp):
    """Store the head's reshaped neutral (Basis) in the DNA, fit the joints and carry it to lower LODs"""
    bl_idname = "mfb.expr_apply_neutral"
    bl_label = "Apply Neutral"

    def execute(self, context):
        bare = set()
        try:
            done = _apply_neutral(self, context, bare=bare)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if done == {"FINISHED"}:
            _warn_unchecked(self, bare)
        return done


class MFB_OT_expr_neutral_from_mesh(_ExprOp):
    """Make the picked mesh the head's neutral: it replaces the Basis (the other shape keys move with it), then
    Apply Neutral runs. With Same Topology it needs the head's LOD 0 vertex count and order; with Any Topology the
    head is wrapped onto it, guided by its landmarks. It is read as it shows, in world space"""
    bl_idname = "mfb.expr_neutral_from_mesh"
    bl_label = "Neutral From Mesh"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        if st.source_topology == "ANY":
            from . import wrap
            return wrap.neutral_from_mesh(self, context)
        bare = set()
        target, why = _mesh_shape(context, st.source_mesh, arm, shapes=False, bare=bare)
        if target is not None and st.transfer_lods:     # _apply_neutral asks again, once the head has changed
            try:
                _lod_meshes(arm, _dna(arm), int(_head_mesh(arm)["mfb_mesh_index"]))
            except _Refused as exc:
                target, why = None, str(exc)
        if target is None:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        _end_game_preview(self, arm)
        head = _head_mesh(arm)
        before = _Geometry([head])
        try:
            local = _local(head, target)
            shift = _set_basis(head, local)
        except BaseException:
            before.restore()
            raise
        try:
            done = _apply_neutral(self, context, before, bare)
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if done == {"CANCELLED"} and np.abs(shift).max() > 0:     # the head changed, the DNA had this neutral
            st.status = f"{head.name} has the neutral of {st.source_mesh.name}, which the DNA already had"
            self.report({"INFO"}, st.status)
            done = {"FINISHED"}
        if done == {"FINISHED"}:
            _warn_unchecked(self, bare)
        return done


def _set_basis(obj, coords) -> np.ndarray:
    """Give a mesh a new Basis (P, 3, its local space). Every shape key keeps its offset from the Basis, as in Edit
    Mode. Returns how far each point moved."""
    shift = (np.asarray(coords, np.float32) - _basis_coords(obj)).astype(np.float32)
    for kb in obj.data.shape_keys.key_blocks if obj.data.shape_keys else []:
        MIO.set_key_positions(kb, MIO.key_positions(kb) + shift)
    MIO.set_positions(obj.data, coords)
    obj.data.update()
    return shift


SEAM_RADIUS_CM = 2.0        # how far from the neck seam a move of it fades, at least (_hold)


def _body_owner(arm):
    """The armature holding the character's body: `arm` itself (one skeleton, or the head's own armature when it
    carries the body DNA), or the body armature its bones follow (split skeletons). None for a head assembled alone."""
    if arm.get(rig.PROP_BODY_DNA) or (arm.get("mfb_role") == "combined" and arm.get("mfb_dna_path")):
        return arm
    for pb in arm.pose.bones:
        for con in pb.constraints:
            t = con.target if con.name.startswith("mfb_follow_body") else None
            if t is not None and (t.get(rig.PROP_BODY_DNA) or (t.get("mfb_role") == "body" and t.get("mfb_dna_path"))):
                return t
    return None


def _body_dna(arm):
    """The body's DNA as it is now: the body rig's working DNA, or for a body assembled without its rig, the DNA file
    it was assembled from. None for a head assembled alone."""
    owner = _body_owner(arm)
    if owner is None:
        return None
    try:
        if owner.get(rig.PROP_BODY_DNA):
            return pose_ui.working_dna(owner, "body")
        return read_dna(owner["mfb_dna_path"], blend_shapes=False)
    except (OSError, ValueError):
        return None                                     # the file is gone or damaged: what needs it says so (_body_path)


def _body_path(arm) -> str | None:
    """The body DNA file _body_dna reads."""
    owner = _body_owner(arm)
    return owner and (owner.get(rig.PROP_BODY_DNA) or owner.get("mfb_dna_path"))


def _shared_joints(arm, dna) -> np.ndarray:
    """(J bools) the joints of the head DNA `dna` that the body has too (spine_04, spine_05, neck, head, clavicles,
    upper arms and their correctives in a MetaHuman): a head-only fit leaves them where they are, or the head and
    body DNA would disagree on them. With no body DNA, the head's joints not named FACIAL_*, which are the body's in
    a MetaHuman (the face's own neck joints are FACIAL_* too, under neck_01 and neck_02)."""
    names = dna.definition.joint_names
    body = _body_dna(arm)
    if body is not None:
        have = set(body.definition.joint_names)
        return np.array([n in have for n in names], bool)
    return np.array([not n.startswith("FACIAL_") for n in names], bool)


def _source_path(owner, kind) -> str:
    """The DNA file a character part was assembled from (before any edit), or its current one if that is gone."""
    first = owner.get(pose_ui.ORIGINAL_PROP.format(kind=kind))
    if first and Path(first).is_file():
        return first
    return owner[pose_ui.KIND_PROP[kind]] if owner.get(pose_ui.KIND_PROP[kind]) else owner["mfb_dna_path"]


def _rigid(arm, dna, mi: int) -> list:
    """core.wrap.rigid for the head's mesh `mi`, as the DNA the head was assembled from has it (_first_dna): a wrap
    with Match Joints off moves and scales an eyeball without the face's joints around it, which could then fall
    within it."""
    return W.rigid(_first_dna(arm, dna, mi), mi)


def _first_joints(arm, dna, mi: int) -> np.ndarray:
    """(J, 3) where the joints are in the DNA the head was assembled from (_first_dna), which tells the joints that
    share a pivot (core.expression.shared_pivots): a wrap of 1.1.0 pulled the lower lip's turn off the jaw's hinge."""
    return W.joints_at(_first_dna(arm, dna, mi))


def _first_dna(arm, dna, mi: int):
    """The DNA the head was assembled from, without its blend shapes. `dna` when that file is the one in use, can't be
    read, lacks the head mesh `mi`, or has other joints or meshes."""
    path, first = _source_path(arm, "head"), dna
    if path and Path(bpy.path.abspath(path)) != Path(bpy.path.abspath(arm["mfb_head_dna"])):
        try:
            first = read_dna(bpy.path.abspath(path), blend_shapes=False)
        except (OSError, ValueError):
            first = dna
        d = first.definition                            # None: a damaged file that has no definition
        if (d is None or d.joint_names != dna.definition.joint_names or d.mesh_names != dna.definition.mesh_names
                or len(first.meshes or ()) <= mi or first.meshes[mi] is None):
            first = dna
    return first


SEAM_PAIR_M = 1e-3          # a head boundary vertex this close to the body's boundary (in the files assembled) meets it
SEAM_GAP_CM = 1e-3          # a seam vertex further than this from the body's is off it
NEUTRAL_TOL_CM = 1e-4       # a neutral that moved no further than this (1 µm: float precision) hasn't changed


class _Seam(NamedTuple):
    """Where a head mesh meets the body."""
    verts: np.ndarray       # its neck seam vertices
    at: np.ndarray          # where the body has them now, in head DNA units
    mesh: int               # the body mesh they meet (its index in the body DNA)
    partners: np.ndarray    # the vertex of that mesh each one meets
    joined: np.ndarray      # whether the files the character was assembled from give both the same normal


def _neck_seam(arm, dna, space, meshes) -> tuple[dict[int, _Seam], str | None]:
    """({head DNA mesh index: its _Seam}, why the seam can't be found, or None) for the head meshes `meshes` of the
    head DNA `dna` (`space`: its character space). The seam is the head mesh's open boundary paired with one body
    mesh's (X.neck_seam), in the DNA files the character was assembled from, so a seam an earlier edit moved is still
    found. ({}, None) for a head alone."""
    owner = _body_owner(arm)
    if owner is None:
        return {}, None
    body = _body_dna(arm)
    if body is None:
        return {}, f"the body's DNA file {_body_path(arm)} can't be read"
    meshes = [k for k in meshes if dna.meshes[k] is not None]
    parts = [b for b, m in enumerate(body.meshes) if m is not None]
    try:
        head_src = read_dna(_source_path(arm, "head"), blend_shapes=False, meshes=set(meshes))
        body_src = read_dna(_source_path(owner, "body"), blend_shapes=False, meshes=set(parts))
    except (OSError, ValueError) as exc:                    # ValueError: not a DNA file, or a damaged one
        return {}, f"a DNA file the character was assembled from can't be read ({exc})"
    hs, bs, bspace = Space.for_dna(head_src), Space.for_dna(body_src), rig.character_space(owner, body)
    for b in parts:
        if body_src.meshes[b] is None or len(body_src.meshes[b].positions) != len(body.meshes[b].positions):
            return {}, f"the body's {body.definition.mesh_names[b]} no longer has the vertex count it was assembled with"
    bodies = [(bs.points(body_src.meshes[b].positions),
               X.boundary_loops(body_src.meshes[b].faces, body_src.meshes[b].layout_positions)) for b in parts]
    out = {}
    for k in meshes:
        src, name = head_src.meshes[k], dna.definition.mesh_names[k]
        if src is None or len(src.positions) != len(dna.meshes[k].positions):
            return {}, f"the head's {name} no longer has the vertex count it was assembled with"
        try:
            idx, which, vert = X.neck_seam(hs.points(src.positions), X.boundary_loops(src.faces, src.layout_positions),
                                           bodies, SEAM_PAIR_M)
        except ValueError as exc:
            return {}, f"{name}: {exc}"
        b = parts[which]
        out[k] = _Seam(idx, _to_dna(space, _to_blender(bspace, body.meshes[b].positions[vert])), b, vert,
                       N.agree(src, idx, hs.C, body_src.meshes[b], vert, bs.C))
    return out, None


def _cm_per_unit(dna) -> float:
    """Centimetres per unit of the DNA's translations."""
    return UNIT_TO_METRES.get(dna.descriptor.translation_unit, 0.01) * 100.0


def _fade_cm(move: float) -> float:
    """How far (cm) from the neck seam a move of it by up to `move` (cm) fades into the mesh: over SEAM_RADIUS_CM, or
    over twice the move if that is more. The mesh is squeezed or stretched there, never folded over."""
    return max(SEAM_RADIUS_CM, 2.0 * move)


def _hold(rest, points, verts, at, cm: float) -> np.ndarray:
    """`points` with the seam vertices `verts` put at `at`, the move fading into the mesh next to them (X.hold_seam)
    over _fade_cm. `cm`: centimetres per unit of the points."""
    most = float(np.linalg.norm(np.asarray(points)[verts] - at, axis=1).max(initial=0.0))
    return X.hold_seam(rest, points, verts, at, _fade_cm(most * cm) / cm)


def _seam_gap(dna, seam) -> float:
    """How far (cm) the seam vertices of `dna` are from where the body has them, at most."""
    return max((float(np.linalg.norm(dna.meshes[k].positions[s.verts] - s.at, axis=1).max())
                for k, s in seam.items() if len(s.verts)), default=0.0) * _cm_per_unit(dna)


def _neck_edge_moved(space, mesh, old, new) -> float:
    """How far (cm) an edit moved the neck edge of a head assembled without a body, at most: the lowest open edge of
    `mesh` (its positions `old` before, `new` after)."""
    loops = X.boundary_loops(mesh.faces, mesh.layout_positions)
    if not loops:
        return 0.0
    height = _to_blender(space, old)[:, 2]
    neck = min(loops, key=lambda loop: float(height[loop].mean()))
    return float(np.linalg.norm(np.asarray(new)[neck] - np.asarray(old)[neck], axis=1).max())


def _normals_off(dna, space, seam, body, body_space) -> bool:
    """Whether a seam vertex of the head and the body's no longer have one normal where the files they were assembled
    from gave them one."""
    return any((s.joined & ~N.agree(dna.meshes[k], s.verts, space.C, body.meshes[s.mesh], s.partners,
                                    body_space.C)).any() for k, s in seam.items())


def _join_normals(dna, space, seam, old_body, body, body_space) -> None:
    """Give the head and the body one normal at each seam vertex again, where the files they were assembled from did:
    each mesh's own normals followed its own half of the surface. The body's stay where it didn't move (N.join)."""
    for b in {s.mesh for s in seam.values()}:
        N.join(old_body.meshes[b], body.meshes[b], body_space.C,
               [(dna.meshes[k], s.verts, s.partners, space.C, s.joined) for k, s in sorted(seam.items())
                if s.mesh == b])


class _FollowingBody:
    """Neck on Body Follows: the body of a character whose neckline a neutral edit moves. Its DNA changes in a copy
    (`dna`; `old` is the working DNA). Raises _Refused, before anything changes, when the body can't follow. `heads`:
    the head's assembled meshes ({index in `head_dna`: object or None}), whose neck edge leads the body's."""

    def __init__(self, st, arm, head_dna, heads: dict[int, object], seam: dict[int, _Seam], lost: str | None):
        self.owner = owner = _body_owner(arm)
        why = lost if owner is not None else f"{arm.name} has no body"
        if not why and not owner.get(rig.PROP_BODY_DNA):
            why = f"{owner.name} has no live body rig, so no working DNA of the body to change"
        if not why and rig.baked(owner):
            why = rig.baked_message(owner)
        if not why and not st.transfer_lods:
            why = "every LOD of the head has to follow too: turn on Update Lower LODs"
        if why:
            raise _Refused(f"The body can't follow the neck: {why}. Set Neck to Free to apply anyway")
        self.old = pose_ui.working_dna(owner, "body")
        self.dna = copy.deepcopy(self.old)
        self.space = _space(owner, self.dna)
        self.lead: dict[int, int] = {}              # {body mesh: the most detailed head mesh that meets it}
        for k in sorted(seam):
            self.lead.setdefault(seam[k].mesh, k)
        self.alone, self.left = self._alone(seam)
        self.objects = {}
        instead = "Assemble the character again, or set Neck to Free"
        for b in sorted([*self.lead, *self.alone]):
            obj = self.objects[b] = _assembled_mesh(owner, self.dna, b, "body", instead)
            if obj is not None and obj.mode == "EDIT":
                raise _Refused(f"{obj.name} is in Edit Mode: switch it to Object Mode, so the body can follow the neck")
        # A mesh with another vertex order has other vertices on its neck edge. Its edges gave most of those away
        # (_reordered), not all: left and right exchanged pass. Two DNAs change here, so the very faces are asked for.
        for dna, objects, then in ((head_dna, heads, "Assemble the character again"), (self.dna, self.objects, instead)):
            for k, obj in objects.items():
                if obj is not None and not build.same_corners(obj.data, dna.meshes[k]):
                    raise _Refused(f"{obj.name} no longer has its DNA mesh's faces and vertex order. {then}")
        self.before = _Geometry([o for o in self.objects.values() if o is not None])
        self.moved: dict[int, np.ndarray] = {}      # the body meshes follow() moved: {mesh index: the edge's vertices}

    def _alone(self, seam: dict[int, _Seam]) -> tuple[dict[int, np.ndarray], list[str]]:
        """({skin of a body LOD no head mesh meets (one the head doesn't have): its neck edge's vertices}, the names
        of those whose neck edge can't be told). The skin is the LOD's mesh named as the most detailed one that meets
        the head, else its largest, as assembling takes it. The edge is an open loop that runs next to that mesh's,
        all the way round: a hole near the neck is next to a part of it only."""
        first, d = min(self.lead), self.dna.definition
        part = d.mesh_names[first].split("_lod")[0] + "_lod"
        skins = []
        for lod in range(len(d.lod_meshes.lods)):
            there = [b for b in map(int, d.lod_meshes.for_lod(lod)) if self.dna.meshes[b] is not None]
            if there and not self.lead.keys() & set(there):
                skins.append(max(there, key=lambda b: (d.mesh_names[b].startswith(part),
                                                       len(self.dna.meshes[b].positions))))
        edge = self.dna.meshes[first].positions[seam[self.lead[first]].partners].astype(np.float64)
        near = SEAM_RADIUS_CM / _cm_per_unit(self.dna)
        out, left = {}, []
        for b in dict.fromkeys(skins):
            m, loops = self.dna.meshes[b], []
            for v in X.boundary_loops(m.faces, m.layout_positions):
                at = m.positions[v].astype(np.float64)
                off = np.linalg.norm(at[:, None] - edge[None], axis=2)
                step = np.linalg.norm(at[:, None] - at[None], axis=2)
                np.fill_diagonal(step, np.inf)                  # then each row's least: how far its neighbour is
                if off.min(1).max() < near and off.min(0).max() < near + step.min(1).max():
                    loops.append(v)
            if loops:
                out[b] = np.concatenate(loops)
            else:
                left.append(d.mesh_names[b])
        return out, left

    def follow(self, dna, space, seam: dict[int, _Seam], points: dict[int, np.ndarray]) -> float:
        """Move the body's neck edge onto the head's, the head's meshes being at `points` ({mesh index: positions}):
        each body mesh takes the edge of the most detailed head LOD that meets it, the move fading into the body, and
        `seam` is updated. The head's other LODs are then held on the body, in `points`. A body LOD no head LOD meets
        moves as the most detailed one does. Returns how far the body's edge moved, at most (cm)."""
        unit, edges, goals = _cm_per_unit(self.dna), dict(self.alone), {}
        for b, k in self.lead.items():
            edges[b] = seam[k].partners
            goals[b] = _to_dna(self.space, _to_blender(space, points[k][seam[k].verts]))
        first = min(self.lead)
        source = self.dna.meshes[first].positions[edges[first]].astype(np.float64)
        for b, edge in self.alone.items():
            at = self.dna.meshes[b].positions[edge].astype(np.float64)
            goals[b] = at + X.lod_transfer(source, goals[first] - source, at)
        far = {b: np.linalg.norm(goals[b] - self.dna.meshes[b].positions[edge], axis=1).max() * unit
               for b, edge in edges.items()}
        self.moved = {b: edge for b, edge in edges.items() if far[b] > NEUTRAL_TOL_CM}
        for b, edge in self.moved.items():
            m = self.dna.meshes[b]
            rest = m.positions.astype(np.float64)
            N.follow_mesh(m, _hold(rest, rest, edge, goals[b], unit))
        for k, s in seam.items():
            at = _to_dna(space, _to_blender(self.space, self.dna.meshes[s.mesh].positions[s.partners]))
            seam[k] = s._replace(at=at)
            if k != self.lead[s.mesh]:
                points[k] = _hold(dna.meshes[k].positions, points[k], s.verts, at, _cm_per_unit(dna))
        return float(max((far[b] for b in self.moved), default=0.0))

    def show(self) -> None:
        """Move the neck edge of the assembled body meshes to where the DNA has it now, fading into them the same
        way. A body reshaped in Blender only (its DNA doesn't have that) keeps its shape away from the neck."""
        cm = _cm_per_unit(self.dna) / self.space.s                  # per Blender unit
        for b, edge in self.moved.items():
            if self.objects[b] is not None:
                basis = _basis_coords(self.objects[b]).astype(np.float64)
                at = _to_blender(self.space, self.dna.meshes[b].positions[edge])
                _set_basis(self.objects[b], _hold(basis, basis, edge, at, cm))


class _Geometry:
    """The points of some meshes, Basis and shape keys included, to give back."""

    def __init__(self, objs):
        self.saved = []
        for o in objs:
            co = MIO.positions(o.data)
            keys = {}
            for kb in o.data.shape_keys.key_blocks if o.data.shape_keys else []:
                keys[kb.name] = MIO.key_positions(kb)
            self.saved.append((o, co, keys))

    def restore(self) -> None:
        for o, co, keys in self.saved:
            MIO.set_positions(o.data, co)
            for name, kco in keys.items():
                kb = o.data.shape_keys.key_blocks.get(name) if o.data.shape_keys else None
                if kb is not None:
                    MIO.set_key_positions(kb, kco)
            o.data.update()


def _apply_neutral(op, context, head_geometry: _Geometry | None = None, bare: set | None = None, *, follow=None,
                   start=None, pending: bool = False):
    """Store the head's Basis as the DNA's neutral, then match joints and carry it to lower LODs. With Neck on Keep
    Seam, the head's seam vertices stay on the body's (see _neck_seam), the edit fading in next to them, and the
    head's Basis is given the same; on Body Follows, the body's go where the head's are (_FollowingBody), and both
    DNAs are written together. Either puts the seam right with nothing sculpted too: a gap or normals that don't match
    there, as 1.0.9 left them, count as a change. Joints the body has too never move (_shared_joints). All or
    nothing: if anything fails before the working copies are written, the working DNAs, the lower LOD meshes, the
    body's, the bones and the head (as `head_geometry` has it, when given) are given back, so the same edit can be
    applied again. Raises _Refused, with that done, when the head can't take it (see _target_head), the body can't
    follow, or a lower LOD has several meshes or another vertex count.
    `follow`, when given, says what else goes with the head: a function of (DNA before, the head's points before and
    after, joints that never move, nearest) giving what core.wrap.followers does. Without it, the lashes and the other
    small parts on the skin follow it, and the eyes and teeth with Eyes and Teeth Follow (_followers, #102). Each
    takes its move on its Basis as Blender has it, so an edit made there stays, and its DNA mesh gets what it shows,
    as the head's does. A small part the edit doesn't move is left as it is; one whose assembled object can't take
    the move (several, another vertex count or order) is left out, with a warning.
    The joints inside the eyes and the teeth (core.wrap.rigid) keep their place in them: they go with them when a
    wrap moves them (`follow`), even with Match Joints off, which leaves the face's own joints where they are, and
    stay when nothing moves them, even with Match Joints on.
    `start`, when given, is the DNA an earlier edit that this one replaces started from: the meshes, their normals and
    the joints are carried from what it has, not from what the earlier edit made of them. `pending`: that edit left
    the lower LODs or the joints out, and this one is to take them along even if the head has its shape already."""
    st = _st(context)
    arm = _arm(context)
    old_dna = _dna(arm)
    lower, bones, saved, geometry, trunk = None, [], pose_ui.commits, head_geometry, None
    try:
        head, mi, why = _target_head(arm, shapes=False, bare=bare)
        if head is None:
            raise _Refused(why)
        lods = _lod_meshes(arm, old_dna, mi, bare) if st.transfer_lods else {}
        _end_game_preview(op, arm)
        space = _space(arm, old_dna)
        basis = _basis_coords(head)
        stored = old_dna.meshes[mi].positions
        new = pose_ui.dna_positions(space, stored, _to_dna(space, basis), basis).astype(np.float64)
        old = old_dna.meshes[mi].positions.astype(np.float64)
        dna = copy.deepcopy(old_dna)            # the working DNA changes only when the working copy is written
        seam, lost = _neck_seam(arm, dna, space, [mi, *lods])
        keep = st.neck == "KEEP" and bool(seam)
        if st.neck == "KEEP" and lost:
            raise _Refused(f"Can't keep the neck seam: {lost}. Set Neck to Free to apply anyway")
        if st.neck == "BODY":
            trunk = _FollowingBody(st, arm, dna, {mi: head, **lods}, seam, lost)
        cm = _cm_per_unit(dna)
        held = seam.get(mi) if keep else None
        shown, still = new, NEUTRAL_TOL_CM / cm
        if held is not None:
            new = _hold(old, new, held.verts, held.at, cm)
            if np.abs(new - shown).max() > still:               # the head shows what the DNA gets
                if geometry is None:
                    geometry = _Geometry([head])
                _set_basis(head, _to_blender(space, new))
        disp = new - old
        moves = np.abs(disp).max() >= still
        # False: nothing is, or only what the seam takes back
        sculpted = pending or (moves and np.abs(shown - old).max() >= still)
        was_off, turned = 0.0, False                            # what is wrong at the seam already
        if keep or trunk:
            body = trunk.old if trunk else _body_dna(arm)
            body_space = _space(_body_owner(arm), body)
            was_off, turned = _seam_gap(old_dna, seam), _normals_off(old_dna, space, seam, body, body_space)
        if not (moves or pending or turned or was_off > NEUTRAL_TOL_CM):
            if new is not shown and np.abs(new - shown).max() > still:
                st.status = "The neutral face has not changed: the head's neck was put back on the body"
                op.report({"INFO"}, st.status)
                return {"FINISHED"}
            op.report({"INFO"}, "The neutral face has not changed")
            return {"CANCELLED"}
        msg = [f"neutral moved up to {np.linalg.norm(disp, axis=1).max() * cm:.2f} cm"]
        if held is not None:
            msg.append(f"neck seam kept ({len(held.verts)} vertices)")
        own = follow is None                                    # the head's own followers, not a wrap's
        follow = follow or _followers(arm, st, mi)
        fixed = _shared_joints(arm, dna)
        rest = old if start is None else start.meshes[mi].positions.astype(np.float64)
        nearest = _nearest(rest)
        parts, pivots = follow(start or old_dna, rest, new, fixed, nearest)
        whole = {n for names, _, _ in W.rigid(dna, mi) for n in names}      # the eyes and teeth
        if not st.transfer_lods:                                # the lower LODs stay whole, as they are,
            lod = dna.definition.mesh_names[mi].split("_lod")[1]            # but the eyes and teeth: all their LODs
            parts = {k: p for k, p in parts.items()                         # share the joints that go with them
                     if dna.definition.mesh_names[k].split("_lod")[1] == lod
                     or dna.definition.mesh_names[k].split("_lod")[0] in whole}
        others, left, shows = {}, [], {}
        for k in list(parts):
            name = dna.definition.mesh_names[k]
            solid = name.split("_lod")[0] in whole
            if own and not solid and np.abs(parts[k] - old_dna.meshes[k].positions).max() < still:
                del parts[k]                                    # far from the edit: it stays, Blender's edits too
                continue
            instead = ("Assemble the head again" if not own else "Assemble the head again, or turn off Eyes and "
                       "Teeth Follow" if solid else "Assemble the head again for it to follow")
            try:
                others[k] = _assembled_mesh(arm, dna, k, "head", instead, bare=bare)
            except _Refused as exc:
                if not own or solid:                            # the eyes and teeth go with the joints inside them
                    raise
                del parts[k]                                    # a small part on the skin: it stays where it is
                left.append(f"{name} didn't follow: {exc}")
                continue
            if own and others[k] is not None:
                # The move goes onto what Blender has (an edit made there kept), and the DNA gets what it shows, as
                # the head's does
                was = old_dna.meshes[k].positions
                at = shows[k] = (_basis_coords(others[k]).astype(np.float64) + _to_blender(space, parts[k])
                                 - _to_blender(space, was))
                parts[k] = pose_ui.dna_positions(space, was, _to_dna(space, at), at).astype(np.float64)
        for k in (mi, *lods, *parts) if start is not None else ():
            m, was = dna.meshes[k], start.meshes[k]
            m.positions, m.normals, m.layout_normals = was.positions, was.normals, was.layout_normals
        points = {mi: new, **_lod_points(dna, lods, rest, new - rest, nearest)}
        if trunk:
            far = trunk.follow(dna, space, seam, points)
            if trunk.moved:
                msg.append(f"the body's neck followed, up to {far:.2f} cm")
        elif keep:
            for k in lods.keys() & seam.keys():
                points[k] = _hold(dna.meshes[k].positions, points[k], seam[k].verts, seam[k].at, cm)
        points.update(parts)
        for k, co in points.items():                                                            # normals follow
            N.follow_mesh(dna.meshes[k], co, skin=N.head_skin(dna.definition.mesh_names[k]))
        if trunk:
            _join_normals(dna, space, seam, body, trunk.dna, body_space)
        elif keep:
            _join_normals(dna, space, seam, body, body, body_space)
        lower = _Geometry([o for o in (*lods.values(), *others.values()) if o is not None])
        for k, obj in {**lods, **others}.items():
            if obj is None:
                continue
            if k in shows:
                _set_basis(obj, shows[k])
                continue
            at = _to_blender(space, dna.meshes[k].positions)
            if not sculpted:                            # only the seam is put right: what Blender has elsewhere stays
                has = _basis_coords(obj).astype(np.float64)
                at = has + (at - _to_blender(space, old_dna.meshes[k].positions))
                if k in seam:
                    at = _hold(at, at, seam[k].verts, _to_blender(space, seam[k].at), cm / space.s)
                if np.abs(at - has).max() <= still * space.s:
                    continue
            _set_basis(obj, at)
        if trunk:
            trunk.show()
        if st.transfer_lods:
            msg.append(f"{len(lods)} lower LODs updated")
        matched = 0
        if st.match_joints or pivots:
            # the joints inside the parts that follow (the eyes', the teeth's) go with them even with Match Joints
            # off: an eyeball moved without its joint turns around where it was
            if st.match_joints:                     # the eyes and teeth staying, so do the joints inside them (pivots)
                first = _first_joints(arm, dna, mi)
                shifts = X.match_joints(dna, mi, new - rest, fixed=fixed, rest=first)
            else:
                shifts = np.zeros((len(dna.definition.joint_names), 3))
            carried = ~fixed if st.match_joints else np.zeros(len(shifts), bool)
            for j, move in pivots.items():
                shifts[j] = move
                carried[j] = True
            if start is not None:                               # they move from where they are now
                shifts[carried] += (W.joints_at(start) - W.joints_at(old_dna))[carried]
            if st.match_joints:                     # a pivot pulled apart goes back together (the jaw's hinge)
                carry = fixed.copy()
                carry[list(pivots)] = True
                X.rejoin(dna, mi, shifts, first, keep=carry)
            if np.abs(shifts).any():                # Match Joints off, the eyes and teeth staying: no bone moves
                X.apply_joint_moves(dna, shifts)
                _move_bones(arm, dna, space, shifts, bones)
            matched = int((np.abs(shifts).sum(1) > 1e-6).sum())
            if st.match_joints:
                msg.append(f"{matched} joints matched"
                           + (f", {int(fixed.sum())} shared with the body kept" if fixed.any() else ""))
            elif matched:
                msg.append(f"{matched} joints of the eyes and teeth moved with them")
        gap = _seam_gap(dna, seam)
        pose_ui.replace_dna(arm, "head", dna)
        also = []
        if trunk and trunk.moved:
            pose_ui.replace_dna(trunk.owner, "body", trunk.dna)
            also = [(trunk.owner, "body")]
        if sculpted:
            done = "Applied neutral: " + ", ".join(msg)
        else:
            mended = []
            if was_off > NEUTRAL_TOL_CM:
                mended.append(f"closed by up to {was_off:.{4 if was_off < 1e-3 else 3}f} cm")
            mended += ["the body's neck followed"] if also else []
            mended += ["its normals match the body's again"] if turned else []
            mended += [f"{matched} joints matched" if st.match_joints
                       else f"{matched} joints of the eyes and teeth moved"] if matched else []
            done = f"Nothing changed but the neck seam ({', '.join(mended)})"
        ex_commit(context, done, also)
        if trunk and trunk.moved and trunk.left:
            op.report({"WARNING"}, f"{', '.join(trunk.left)} didn't follow the neck: no head LOD meets it, and it has "
                                   f"no open edge all along the neck of the body's most detailed LOD")
        alone = 0.0
        if st.neck == "KEEP" and not seam and not lost:         # nothing to keep it to: said, or it shows in Unreal
            alone = _neck_edge_moved(space, dna.meshes[mi], old, dna.meshes[mi].positions) * cm
        if alone > SEAM_GAP_CM:
            op.report({"WARNING"}, f"The neck edge moved up to {alone:.3f} cm: {arm.name} has no body for Keep Seam to "
                                   f"hold it to, so the head won't meet the body it goes on. Assemble it with that body")
        elif lost:
            op.report({"WARNING"}, f"The neck seam wasn't checked: {lost}")
        elif gap > SEAM_GAP_CM:
            op.report({"WARNING"}, f"The neck seam is up to {gap:.3f} cm off the body. Apply again with Neck on "
                                   f"Keep Seam to put it back, or on Body Follows to bring the body to it")
        for why in left:
            op.report({"WARNING"}, why)
    except BaseException as exc:
        if pose_ui.commits != saved:
            raise RuntimeError(f"The neutral was saved to the working copy, then this failed: {exc!r}") from exc
        _undo([lambda: pose_ui.replace_dna(arm, "head", old_dna),
               lambda: rig.forget(arm, "head"),
               trunk and (lambda: pose_ui.replace_dna(trunk.owner, "body", trunk.old)),
               trunk and (lambda: rig.forget(trunk.owner, "body")),
               trunk and trunk.before.restore,
               lower and lower.restore,
               bones and (lambda: _put_bones(arm, bones)),
               geometry and geometry.restore])
        raise
    _refresh_normals(op, dna, space, {mi: head, **lods, **others})
    if trunk:
        _refresh_normals(op, trunk.dna, trunk.space, {b: trunk.objects[b] for b in trunk.moved})
    return {"FINISHED"}


def _followers(arm, st, mi: int):
    """What goes with the head when Apply Neutral is given nothing else (core.wrap.followers): the lashes and the other
    small parts on its skin; with Eyes and Teeth Follow, the eyeballs and the teeth too, and the joints inside them.
    Without it, those joints stay where the eyes and teeth do, rather than take their parents' move from Match
    Joints."""
    def follow(dna, old, new, fixed, nearest):
        head = None
        if st.follow_eyes:
            try:
                head = W.Head(dna.meshes[mi])
            except W.NotAHead as exc:
                raise _Refused(f"Eyes and Teeth Follow can't find the lids and lips of the head ({exc}). Turn it off "
                               f"to apply") from exc
        return W.followers(dna, mi, head, old, new, fixed, nearest, _rigid(arm, dna, mi), carry=st.follow_eyes)
    return follow


def _refresh_normals(op, dna, space, objects) -> None:
    """Give the reshaped meshes ({mesh index: object or None}) the normals assembling the new DNA would: the custom
    normals Blender carried along may have drifted from the DNA's (at the neck, the head's from the body's)."""
    for k, obj in objects.items():
        if obj is None:
            continue
        try:
            if not build.refresh_normals(obj, dna.meshes[k], space, N.head_skin(dna.definition.mesh_names[k])):
                op.report({"WARNING"}, f"{obj.name}: its corners aren't its DNA mesh's, normals left as they were")
        except Exception as exc:                      # the neutral is saved; the normals are only what Blender shows
            op.report({"WARNING"}, f"{obj.name}: normals not refreshed ({exc})")


def _lod_meshes(arm, dna, mi, bare: set | None = None) -> dict[int, object]:
    """{mesh index: its assembled object, or None when it wasn't assembled} for the lower LODs of the head's DNA mesh
    `mi`. Only head meshes count (a body DNA's meshes have indexes of their own). Raises _Refused, before anything
    changes, when a lower LOD has several meshes (a duplicate) or one whose vertex count or order isn't its DNA
    mesh's. `bare`: see _reordered. While the game LOD preview runs, its own meshes don't count, the user's copies of
    them do: ending it deletes the first and leaves the others."""
    kept = G.copies_kept(arm)
    part = dna.definition.mesh_names[mi].split("_lod")[0]
    out = {}
    for k, name in enumerate(dna.definition.mesh_names):
        if k == mi or not name.startswith(part + "_lod") or dna.meshes[k] is None:
            continue
        out[k] = _assembled_mesh(arm, dna, k, "head", "Assemble the head again, or turn off Update Lower LODs", kept,
                                 bare)
    return out


def _assembled_mesh(arm, dna, k: int, role: str, instead: str, kept=frozenset(), bare: set | None = None):
    """The object assembled for mesh `k` of the DNA of the armature's head or body (`role`), or None. Raises _Refused
    when there are several or its vertex count or order isn't its DNA mesh's (`instead`: what to do then). `kept`:
    the copies of the game LOD preview's meshes that count too (see _lod_meshes). `bare`: see _reordered."""
    objs = [o for o in arm.children if o.type == "MESH" and int(o.get("mfb_mesh_index", -1)) == k
            and (G.PROP_BUILT not in o or o in kept) and o.get("mfb_role", "head") == role]
    if len(objs) > 1:
        raise _Refused(f"{arm.name} has {len(objs)} meshes for {dna.definition.mesh_names[k]} "
                       f"({', '.join(o.name for o in objs)}): delete the copies, or unparent them from the armature")
    n = len(dna.meshes[k].positions)
    if objs and len(objs[0].data.vertices) != n:
        raise _Refused(f"{objs[0].name} has {len(objs[0].data.vertices)} vertices and its DNA mesh {n}: its "
                       f"topology was changed. {instead}")
    if objs and _reordered(objs[0].name, dna.meshes[k], _edges(objs[0].data), bare):
        raise _Refused(f"The faces of {objs[0].name} suggest another vertex order than its DNA mesh. {instead}")
    return objs[0] if objs else None


def _nearest(rest):
    """The points of `rest` nearest to others, as expression.lod_transfer asks for them: a function of (points, how
    many) giving their indices and distances."""
    tree = kdtree.KDTree(len(rest))
    for i, p in enumerate(rest):
        tree.insert(p, i)
    tree.balance()

    def nearest(points, k):
        idx = np.zeros((len(points), k), np.intp); dist = np.zeros((len(points), k))
        for r, p in enumerate(points):
            hits = tree.find_n(p, k)
            for c, (_, i, d) in enumerate(hits):
                idx[r, c], dist[r, c] = i, d
        return idx, dist
    return nearest


def _lod_points(dna, lods, lod0_rest, disp, nearest) -> dict[int, np.ndarray]:
    """{mesh index: its points} once the LOD 0 neutral's move (`disp`) is carried to the lower LOD meshes `lods`.
    `nearest`: see _nearest."""
    out = {}
    for k in lods:
        rest = dna.meshes[k].positions.astype(np.float64)
        out[k] = rest + X.lod_transfer(lod0_rest, disp, rest, nearest=nearest)
    return out


def _put_bones(arm, bones) -> None:
    """Put edit bones back where _move_bones found them ([(name, matrix)])."""
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = arm
    set_mode(arm, "EDIT")
    try:
        for name, m in reversed(bones):
            eb = arm.data.edit_bones.get(name)
            if eb:
                eb.matrix = m
    finally:
        set_mode(arm, "OBJECT")
        vl.objects.active = prev


def _move_bones(arm, dna, space, moves_dna, journal: list | None = None) -> None:
    """Shift edit bones by the joint moves (rest pose), keeping their orientation. Each bone's matrix before its
    move goes into `journal`, for _put_bones."""
    names = dna.definition.joint_names
    moves_b = _to_blender(space, moves_dna)
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = arm
    set_mode(arm, "EDIT")
    try:
        for j, name in enumerate(names):
            if np.abs(moves_b[j]).max() < 1e-9:
                continue
            eb = arm.data.edit_bones.get(name)
            if eb:
                m = eb.matrix.copy()
                if journal is not None:
                    journal.append((name, m.copy()))
                m.translation = m.translation + type(m.translation)(moves_b[j])
                eb.matrix = m
        # bones added with Extra Bones go with the nearest joint above them that moved
        index = {n: j for j, n in enumerate(names)}
        for eb in arm.data.edit_bones:
            if not eb.get(rig.PROP_EXTRA):
                continue
            up = eb.parent
            while up is not None and up.get(rig.PROP_EXTRA):
                up = up.parent
            j = index.get(up.name) if up is not None else None
            if j is None or np.abs(moves_b[j]).max() < 1e-9:
                continue
            m = eb.matrix.copy()
            if journal is not None:
                journal.append((eb.name, m.copy()))
            m.translation = m.translation + type(m.translation)(moves_b[j])
            eb.matrix = m
    finally:
        set_mode(arm, "OBJECT")
        vl.objects.active = prev


class MFB_OT_expr_match_joints(_ExprOp):
    """Fit the joints to the current neutral face (least squares on skin weights)"""
    bl_idname = "mfb.expr_match_joints"
    bl_label = "Run Joints Matching"

    def execute(self, context):
        arm = _arm(context)
        try:                                        # the face is matched to where it was in that file
            original = read_dna(_original_path(arm), blend_shapes=False)
        except (OSError, ValueError):
            self.report({"ERROR"}, f"Can't read the DNA {arm.name} was assembled from, to see how far the face has "
                                   f"moved: put the original file back at {_original_path(arm)}")
            return {"CANCELLED"}
        _end_game_preview(self, arm)
        dna = _dna(arm)
        head = _head_mesh(arm)
        mi = int(head["mfb_mesh_index"])
        space = _space(arm, dna)
        disp = dna.meshes[mi].positions.astype(np.float64) - original.meshes[mi].positions
        fixed = _shared_joints(arm, dna)
        # the joints inside an eyeball or the teeth keep their place in it (#99): where a wrap moved them with it, or
        # where they were, for a part that hasn't moved. Which joints those are, the DNA from before says, as it did
        # for the wrap: around a moved eyeball, others could fall within it. It also says which share a pivot
        same = (original.definition.joint_names == dna.definition.joint_names
                and original.definition.mesh_names == dna.definition.mesh_names)
        now, was = W.joints_at(dna), W.joints_at(original)
        moves = X.match_joints(dna, mi, disp, fixed=fixed, rest=was if same else None)
        carry = fixed.copy()
        for _, k, inside in W.rigid(original, mi) if same else ():
            rest, at = (np.asarray(m.meshes[k].positions, np.float64) for m in (original, dna))
            if rest.shape == at.shape:
                j = inside & ~fixed
                moves[j] = W.put(W.similar(rest, at), was[j]) - now[j]
                carry |= j
        X.rejoin(dna, mi, moves, was if same else None, keep=carry)   # a pivot pulled apart goes back together
        bones, saved = [], pose_ui.commits
        with pose_ui.all_or_nothing(arm, "head"):
            try:
                X.apply_joint_moves(dna, moves)
                _move_bones(arm, dna, space, moves, bones)
                ex_commit(context, f"Joints matching moved {int((np.abs(moves).sum(1) > 1e-6).sum())} joints"
                                   + (f", kept the {int(fixed.sum())} the body shares" if fixed.any() else ""))
            except BaseException:
                if pose_ui.commits == saved:
                    _put_bones(arm, bones)
                raise
        return {"FINISHED"}


class MFB_OT_expr_copy_joints(_ExprOp):
    """Copy the selected expression's joint motion to the expression named in Copy Joints To"""
    bl_idname = "mfb.expr_copy_joints"
    bl_label = "Copy Expression Joints"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        dna = _dna(arm)
        target = next((e for e in st.expressions if e.name == st.copy_target), None)
        if target is None:
            self.report({"ERROR"}, f"No expression named {st.copy_target!r}")
            return {"CANCELLED"}
        with pose_ui.all_or_nothing(arm, "head"):
            n = X.copy_expression_joints(dna, _current(context).control, target.control)
            ex_commit(context, f"Copied {n} joints from {_current(context).name} to {target.name}")
        return {"FINISHED"}


class MFB_OT_expr_apply_skin(_ExprOp):
    """Store the head's vertex groups as the DNA skin weights"""
    bl_idname = "mfb.expr_apply_skin"
    bl_label = "Apply Skin Weights"

    def execute(self, context):
        arm = _arm(context)
        _end_game_preview(self, arm)
        dna = _dna(arm)
        with pose_ui.all_or_nothing(arm, "head"):
            total, kept = self.store(arm, dna)
            ex_commit(context, f"Stored skin weights of {total} meshes"
                      + (f"; {kept} vertices with no weight on a joint of the DNA keep the DNA's" if kept else ""))
        return {"FINISHED"}

    @staticmethod
    def store(arm, dna) -> tuple[int, int]:
        """Put the weights of the head and of the selected head meshes in `dna`. A weight on a bone added with Extra
        Bones, which the DNA can't have, goes to the joint its chain hangs from; a vertex without a weight on any
        joint keeps what the DNA has. Returns (how many meshes, how many such vertices)."""
        names = {n: j for j, n in enumerate(dna.definition.joint_names)}
        for b in arm.data.bones:
            up = b
            while up is not None and up.get(rig.PROP_EXTRA):
                up = up.parent
            if up is not None and up != b and up.name in names:
                names.setdefault(b.name, names[up.name])
        total = kept = 0
        for obj in [o for o in arm.children if o.type == "MESH" and "mfb_mesh_index" in o and o.get("mfb_role") != "body"
                    and (o.select_get() or o == _head_mesh(arm))]:
            mi = int(obj["mfb_mesh_index"])
            gname = {g.index: g.name for g in obj.vertex_groups}
            weights, joints = [], []
            for i, v in enumerate(obj.data.vertices):
                w: dict[int, float] = {}
                for g in v.groups:
                    j = names.get(gname.get(g.group))
                    if j is not None and g.weight > 0:
                        w[j] = w.get(j, 0.0) + g.weight
                if not w and i < len(dna.meshes[mi].skin_weights):
                    w = dict(zip(dna.meshes[mi].skin_joints[i].tolist(), dna.meshes[mi].skin_weights[i].tolist()))
                    kept += 1
                weights.append(np.array(list(w.values()), np.float32))
                joints.append(np.array(list(w), np.uint16))
            X.set_skin_weights(dna, mi, weights, joints)
            total += 1
        return total, kept


class MFB_OT_expr_bookmark(_ExprOp):
    """Bookmarks: save the current face, apply one, remove one, or add the built-in presets"""
    bl_idname = "mfb.expr_bookmark"
    bl_label = "Bookmark"
    action: EnumProperty(items=(("ADD", "Add", ""), ("APPLY", "Apply", ""), ("REMOVE", "Remove", ""),
                                ("PRESET_EYES", "Eyes Preset", ""), ("PRESET_FULL", "Full Face Preset", "")))

    def bake_ok(self, context) -> bool:
        # Apply sets the raw controls, and Add saves them, which may not be the baked face shown
        return self.action not in ("APPLY", "ADD")

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        root = arm.pose.bones.get(rig.FACE_ROOT)
        rt = rig.runtime(arm, "head")
        if self.action in ("APPLY", "REMOVE") and st.bookmarks and not 0 <= st.bookmark_index < len(st.bookmarks):
            self.report({"ERROR"}, "Select a bookmark in the list first")
            return {"CANCELLED"}
        if self.action == "ADD":
            b = st.bookmarks.add()
            b.name = st.bookmark_name or f"Bookmark {len(st.bookmarks)}"
            b.values = json.dumps({a: float(root[a]) for a in rt.raw_attrs if "_q" not in a and root.get(a, 0)})
        elif self.action == "APPLY" and st.bookmarks:
            _show_raw(arm, json.loads(st.bookmarks[st.bookmark_index].values))
        elif self.action == "REMOVE" and st.bookmarks:
            st.bookmarks.remove(st.bookmark_index)
            st.bookmark_index = max(0, st.bookmark_index - 1)
        elif self.action.startswith("PRESET"):
            graph = _graph(arm)
            for c, e in graph.items():
                if e.is_psd or (self.action == "PRESET_EYES" and not any(w in e.name.lower() for w in EYE_WORDS)):
                    continue
                b = st.bookmarks.add()
                b.name = e.name
                b.values = json.dumps(_expression_values(arm, graph, c))
        return {"FINISHED"}


class MFB_OT_expr_bookmark_file(_ExprOp):
    """Export or import the bookmarks as a JSON file"""
    bl_idname = "mfb.expr_bookmark_file"
    bl_label = "Bookmarks File"
    export: BoolProperty(default=True)
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = _st(context)
        if self.export:
            Path(self.filepath).write_text(json.dumps([{"name": b.name, "values": json.loads(b.values)}
                                                       for b in st.bookmarks], indent=1), encoding="utf-8")
        else:
            for item in json.loads(Path(self.filepath).read_text(encoding="utf-8")):
                b = st.bookmarks.add(); b.name = item["name"]; b.values = json.dumps(item["values"])
        return {"FINISHED"}


class MFB_OT_expr_rom(_ExprOp):
    """Key a range-of-motion test: each expression goes 0 -> 1 -> 0 in turn (Raw mode keys)"""
    bl_idname = "mfb.expr_rom"
    bl_label = "Range-of-Motion Animation"
    eyes_only: BoolProperty(name="Eyes Only", default=False)

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        problem = keying.action_problem(arm)
        if problem:
            self.report({"ERROR"}, problem)
            return {"CANCELLED"}
        graph = _graph(arm)
        root = arm.pose.bones.get(rig.FACE_ROOT)
        rt = rig.runtime(arm, "head")
        arm[rig.PROP_DRIVE] = "RAW"
        rig.drop_seed_keys(arm)
        attrs = [a for a in rt.raw_attrs if "_q" not in a]
        exprs = [e for c, e in sorted(graph.items()) if not e.is_psd
                 and (not self.eyes_only or any(w in e.name.lower() for w in EYE_WORDS))]
        frame, step = context.scene.frame_start, st.rom_step
        # a run before this one (more frames per expression, or all expressions before Eyes Only) keyed the same
        # attributes: its keys from the start frame on go, or its expressions would play through this run's, and on
        # after its last frame
        ad = arm.animation_data
        fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
        for fc in [fcurves.find(f'pose.bones["{rig.FACE_ROOT}"]["{a}"]') for a in attrs] if fcurves is not None else ():
            if fc is None:
                continue
            points = fc.keyframe_points
            for i in range(len(points) - 1, -1, -1):
                if points[i].co[0] >= frame:
                    points.remove(points[i], fast=True)
            fc.update()
        for a in attrs:
            root[a] = 0.0
            root.keyframe_insert(f'["{a}"]', frame=frame, group="ROM")
        for e in exprs:
            for f, v in ((frame, 0.0), (frame + step // 2, 1.0), (frame + step, 0.0)):
                root[e.name] = v
                root.keyframe_insert(f'["{e.name}"]', frame=f, group="ROM")
            frame += step
        context.scene.frame_end = frame
        st.status = f"Keyed {len(exprs)} expressions over {frame - context.scene.frame_start} frames"
        return {"FINISHED"}


class MFB_OT_expr_settings_file(_ExprOp):
    """Save or load the editor settings (mode, propagation, locks, colours, bookmarks)"""
    bl_idname = "mfb.expr_settings_file"
    bl_label = "Settings File"
    save: BoolProperty(default=True)
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = _st(context)
        if self.save:
            data = {"mode": st.mode, "propagation": st.propagation, "strength": st.strength,
                    "match_joints": st.match_joints, "transfer_lods": st.transfer_lods,
                    "follow_eyes": st.follow_eyes, "neck": st.neck, "rom_step": st.rom_step,
                    "locked": [e.name for e in st.expressions if e.locked],
                    "colours": {e.name: e.colour for e in st.expressions if e.colour != "NONE"},
                    "bookmarks": [{"name": b.name, "values": json.loads(b.values)} for b in st.bookmarks]}
            Path(self.filepath).write_text(json.dumps(data, indent=1), encoding="utf-8")
        else:
            data = json.loads(Path(self.filepath).read_text(encoding="utf-8"))
            if "neck" not in data and "keep_neck_seam" in data:          # a file saved before the Neck menu
                data["neck"] = ("KEEP" if data["keep_neck_seam"] else "BODY" if data.get("body_follows") else "FREE")
            for k in ("mode", "propagation", "strength", "match_joints", "transfer_lods", "follow_eyes", "neck",
                      "rom_step"):
                if k in data:                               # one saved by an older version may lack some
                    setattr(st, k, data[k])
            for e in st.expressions:
                e.locked = e.name in data.get("locked", [])
                e.colour = data.get("colours", {}).get(e.name, "NONE")
            st.bookmarks.clear()
            for item in data.get("bookmarks", []):
                b = st.bookmarks.add(); b.name = item["name"]; b.values = json.dumps(item["values"])
            # the file may hold fewer bookmarks than the row that was selected
            st.bookmark_index = min(max(st.bookmark_index, 0), max(len(st.bookmarks) - 1, 0))
        return {"FINISHED"}


class MFB_OT_expr_save_dna(_ExprOp):
    """Write the edited head DNA (as it is in memory) to a file"""
    bl_idname = "mfb.expr_save_dna"
    bl_label = "Save MetaHuman DNA"

    def execute(self, context):
        st = _st(context)
        path = bpy.path.abspath(st.file_path)
        if not path.lower().endswith(".dna"):
            self.report({"ERROR"}, "Set File to a .dna path")
            return {"CANCELLED"}
        write_dna(_dna(_arm(context)), path)
        self.report({"INFO"}, f"Saved {Path(path).name}")
        return {"FINISHED"}


class MFB_OT_expr_export_fbx(_ExprOp):
    """Export the head (meshes, skeleton, shape keys) as FBX, Y-up or Z-up"""
    bl_idname = "mfb.expr_export_fbx"
    bl_label = "Export FBX"

    def execute(self, context):
        st = _st(context)
        arm = _arm(context)
        _end_game_preview(self, arm)
        path = bpy.path.abspath(st.file_path)
        if not path.lower().endswith(".fbx"):
            self.report({"ERROR"}, "Set File to a .fbx path")
            return {"CANCELLED"}
        objs = [arm, *[o for o in arm.children if o.type == "MESH" and o.visible_get()]]
        from .ctx import window_override
        with context.temp_override(**window_override(), selected_objects=objs, active_object=arm):
            bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"ARMATURE", "MESH"},
                                     axis_up=st.export_up, axis_forward="-Z" if st.export_up == "Y" else "Y",
                                     add_leaf_bones=False, use_armature_deform_only=False, bake_anim=False,
                                     global_scale=1.0, apply_unit_scale=True)
        self.report({"INFO"}, f"Exported {Path(path).name} ({st.export_up}-up)")
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI


class MFB_UL_expressions(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        st = _st(context)
        row = layout.row(align=True)
        ic = COLOUR_ICON.get(item.colour, "BLANK1") if item.colour != "NONE" else (
            "LAYER_ACTIVE" if item.marked and st.highlight else ("NODETREE" if item.is_psd else "SHAPEKEY_DATA"))
        row.label(text=item.name, icon=ic)
        arm = st.armature
        lod = G.game_lod(arm) if arm is not None else 0
        reach = _reach(arm, lod) if lod else None
        if reach is not None and _moves(_reach(arm, 0), item.control) and not _moves(reach, item.control):
            row.label(text="", icon="HIDE_ON")          # moves the face at LOD 0, nothing at the game LOD
        row.prop(item, "locked", text="", icon="LOCKED" if item.locked else "UNLOCKED", emboss=False)

    def filter_items(self, context, data, propname):
        st = _st(context)
        items = getattr(data, propname)
        flt = []
        for it in items:
            show = (st.filter_psd or not it.is_psd) and (not st.isolate or it.marked)
            if self.filter_name and self.filter_name.lower() not in it.name.lower():
                show = False
            flt.append(self.bitflag_filter_item if show else 0)
        return flt, []


_REACH_ROWS = (("Shapes", "SHAPEKEY_DATA", "shapes"), ("Joints", "BONE_DATA", "joints"),
               ("Wrinkle maps", "TEXTURE", "maps"))


def _count(reach: X.LODReach, kind: str, control: int | None) -> int:
    if control is None:
        return getattr(reach, f"{kind}_total")
    per = getattr(reach, kind)
    return int(per[control]) if control < len(per) else 0


def _moves(reach: X.LODReach, control: int) -> bool:
    return any(_count(reach, kind, control) for _, _, kind in _REACH_ROWS)


def _draw_reach(layout, low: X.LODReach, top: X.LODReach, control: int | None = None) -> None:
    """One line per kind: how many the game LOD keeps of LOD 0's, in red when it keeps none."""
    col = layout.column(align=True)
    for label, icon, kind in _REACH_ROWS:
        at, of = _count(low, kind, control), _count(top, kind, control)
        if control is not None and not of:
            continue
        line = col.row()
        line.alert = of > 0 and at == 0
        line.label(text=f"{label}: {at} of {of}", icon=icon)


class MFB_UL_bookmarks(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.name, icon="BOOKMARKS")


def _draw_landmarks(box, st) -> None:
    from . import wrap
    if st.source_mesh is None:
        box.label(text="Pick a head, placed over this one", icon="INFO")
        return
    needed, optional = wrap.counts(st.source_mesh)
    total, left = len(wrap.W.NEEDED), wrap.to_place(wrap.landmarks(st.source_mesh))
    box.label(text=f"Landmarks: {needed} of {total} needed, {optional} optional", icon="INFO" if left else "CHECKMARK")
    if left and needed == total:
        box.label(text=left, icon="ERROR")
    row = box.row(align=True)
    row.operator("mfb.expr_wrap_landmarks", icon="CURSOR")
    row.operator("mfb.expr_wrap_from_empties", text="", icon="EMPTY_AXIS")
    row.operator("mfb.expr_wrap_clear", text="", icon="X")
    box.prop(st, "wrap_face_only")


class MFB_PT_expression(bpy.types.Panel):
    bl_label = "Expression Editor"
    bl_idname = "MFB_PT_expression"
    bl_ui_units_x = 18          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = _st(context)
        layout = self.layout
        row = layout.row(align=True)
        row.prop(st, "armature", text="")
        row.operator("mfb.expr_load", text="", icon="FILE_FOLDER")
        row.operator("mfb.expr_refresh", text="", icon="FILE_REFRESH")
        if _arm(context) is None:
            layout.label(text="Load or pick an assembled head")
            return
        layout.prop(st, "mode", expand=True)
        if st.status:
            layout.label(text=st.status, icon="INFO")
        arm = _arm(context)
        lod = G.game_lod(arm)
        low = top = None
        box = layout.box()
        row = box.row(align=True)
        row.prop(st, "game_lod")
        row.operator("mfb.expr_game_lod_preview", text="Preview", icon="HIDE_OFF", depress=G.previewing(arm, "head"))
        from . import body_lod_ui                       # (it imports body_ui, which imports this module)
        body_lod_ui.draw_in_expression_editor(box, context, arm)
        if lod:
            low, top = _reach(arm, lod), _reach(arm, 0)
            if low is None:
                box.label(text="Refresh the expressions to see what it keeps", icon="FILE_REFRESH")
            else:
                box.label(text=f"LOD {lod} keeps, of LOD 0's:")
                _draw_reach(box, low, top)
        if G.previewing(arm) and st.mode in ("NEUTRAL", "SKIN"):
            box.label(text="End the preview to edit the head: it shows another LOD", icon="ERROR")
        if st.mode == "NEUTRAL":
            layout.label(text="Edit or sculpt the head's Basis, then:")
            col = layout.column(align=True)
            col.prop(st, "match_joints"); col.prop(st, "transfer_lods"); col.prop(st, "follow_eyes")
            layout.prop(st, "neck")
            layout.operator("mfb.expr_apply_neutral", icon="CHECKMARK")
            row = layout.row(align=True)
            row.prop(st, "source_mesh", text="")
            row.operator("mfb.expr_neutral_from_mesh", icon="MESH_DATA")
            layout.row(align=True).prop(st, "source_topology", expand=True)
            if st.source_topology == "ANY":
                _draw_landmarks(layout.box(), st)
            box = layout.box()
            row = box.row(align=True)
            row.prop(st, "fit_reference", text="")
            row.operator("mfb.expr_fit_report", icon="DRIVER_DISTANCE")
            row = box.row(align=True)
            row.prop(st, "fit_colours")
            sub = row.row(align=True)
            sub.active = st.fit_colours
            sub.prop(st, "fit_full_mm")
            box.operator("mfb.expr_fit_region", icon="GROUP_VERTEX")
            box = layout.box()
            box.label(text="Select the painted mesh(es), then:")
            box.operator("mfb.expr_texture_transfer", icon="TEXTURE")
            row = box.row(align=True)
            row.prop(st, "transfer_size", text="")
            row.prop(st, "transfer_distance_mm")
            box.prop(st, "transfer_feather")
            row = box.row(align=True)
            row.operator("mfb.expr_texture_region", icon="GROUP_VERTEX")
            row.operator("mfb.expr_texture_restore", icon="LOOP_BACK")
            box = layout.box()
            box.label(text="Neck Seam Match:")
            box.operator("mfb.expr_neck_check", icon="VIEWZOOM")
            row = box.row(align=True)
            row.prop(st, "seam_match_side", expand=True)
            box.prop(st, "seam_match_band_cm")
            row = box.row(align=True)
            row.operator("mfb.expr_neck_match", icon="BRUSH_DATA")
            row.operator("mfb.expr_neck_restore", icon="LOOP_BACK")
        elif st.mode == "SKIN":
            layout.label(text="Weight-paint the head (and selected meshes), then:")
            layout.operator("mfb.expr_apply_skin", icon="MOD_VERTEX_WEIGHT")
        elif st.mode == "JOINTS":
            layout.operator("mfb.expr_match_joints", icon="BONE_DATA")
            row = layout.row(align=True)
            row.prop(st, "copy_target")
            row.operator("mfb.expr_copy_joints", text="Copy", icon="COPYDOWN")
        layout.template_list("MFB_UL_expressions", "", st, "expressions", st, "expr_index", rows=8)
        row = layout.row(align=True)
        row.prop(st, "filter_psd", toggle=True)
        row.prop(st, "isolate", toggle=True, text="Isolate")
        row.prop(st, "highlight", toggle=True, text="Highlight")
        row = layout.row(align=True)
        for d, label in (("UP", "Upstream"), ("DOWN", "Downstream"), ("BOTH", "Both")):
            row.operator("mfb.expr_branch", text=label).direction = d
        e = st.expressions[st.expr_index] if 0 <= st.expr_index < len(st.expressions) else None
        if e is not None:
            row = layout.row(align=True)
            row.prop(e, "colour", text="")
            row.operator("mfb.expr_lock", icon="LOCKED")
            if low is not None:
                sub = layout.box()
                own = "its own correction" if e.is_psd else "it"    # Preview Selected adds a corrective's inputs
                if not _moves(top, e.control):
                    sub.label(text=f"{e.name}: {own} moves nothing yet")
                else:
                    sub.label(text=f"{e.name}, {own}, at LOD {lod}:" if e.is_psd else f"{e.name} at LOD {lod}:")
                    _draw_reach(sub, low, top, e.control)
                    if not _moves(low, e.control):
                        sub.label(text=f"{own.capitalize()} doesn't show in the game", icon="HIDE_ON")
        row = layout.row(align=True)
        row.operator("mfb.expr_preview", icon="HIDE_OFF")
        row.operator("mfb.expr_neutral", icon="LOOP_BACK")
        if st.mode == "EXPRESSION":
            box = layout.box()
            if e is not None and low is not None and not _count(low, "shapes", e.control):
                box.label(text=f"A sculpt goes into the shape, which LOD {lod} doesn't use", icon="ERROR")
            row = box.row(align=True)
            row.operator("mfb.expr_sculpt", icon="SCULPTMODE_HLT")
            row.operator("mfb.expr_apply_sculpt", icon="CHECKMARK")
            box.prop(st, "keep_sculpt")
            row = box.row(align=True)
            row.prop(st, "source_mesh", text="")
            row.operator("mfb.expr_apply_mesh", icon="MESH_DATA")
            row = box.row(align=True)
            row.prop(st, "source_collection", text="")
            row.operator("mfb.expr_apply_collection", icon="OUTLINER_COLLECTION")
            row = box.row(align=True)
            row.prop(st, "mirror_direction", text="")
            row.prop(st, "mirror_strength", text="Strength", slider=True)
            row = box.row(align=True)
            middle = e is not None and M.in_middle(e.name)     # by its name: the DNA may not be read yet
            row.operator("mfb.expr_mirror", text="Make Symmetrical" if middle else "Mirror", icon="MOD_MIRROR")
            row.operator("mfb.expr_mirror", text="Mirror All Changed").every = True
            box.prop(st, "propagation")
            box.prop(st, "strength", slider=True)
            graph = _panel_graph(arm) if st.propagation == "KEEP" and st.strength > 0 else None
            for c in _overlap_targets(context, arm, graph) if graph else []:
                over = _keep_overlaps(arm, c, st)
                if over:
                    row = box.row(align=True)
                    row.label(text=f"{graph[c].name}: can't keep {len(over)} poses", icon="ERROR")
                    row.operator("mfb.expr_keep_overlaps", text="", icon="TEXT").control = c
            if graph and st.source_collection is not None:
                op = box.operator("mfb.expr_keep_overlaps", text=f"Poses Keep Can't Keep in {st.source_collection.name}",
                                  icon="TEXT")
                op.collection = True
            row = box.row(align=True)
            row.operator("mfb.expr_previews", text="Preview Downstream").selected_only = True
            op = row.operator("mfb.expr_previews", text="Unlocked Only"); op.unlocked_only = True
            row.operator("mfb.expr_delete_previews", text="", icon="TRASH")
            from . import edit_layers
            edit_layers.draw(layout, context)


class MFB_PT_expression_helpers(bpy.types.Panel):
    bl_label = "Bookmarks, Animation and Files"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = _st(context)
        layout = self.layout
        layout.template_list("MFB_UL_bookmarks", "", st, "bookmarks", st, "bookmark_index", rows=4)
        layout.prop(st, "bookmark_name")
        row = layout.row(align=True)
        for a, label in (("ADD", "Add"), ("APPLY", "Apply"), ("REMOVE", "Remove")):
            row.operator("mfb.expr_bookmark", text=label).action = a
        row = layout.row(align=True)
        row.operator("mfb.expr_bookmark", text="Eyes Preset").action = "PRESET_EYES"
        row.operator("mfb.expr_bookmark", text="Full Preset").action = "PRESET_FULL"
        row = layout.row(align=True)
        row.operator("mfb.expr_bookmark_file", text="Export Bookmarks").export = True
        row.operator("mfb.expr_bookmark_file", text="Import Bookmarks").export = False
        row = layout.row(align=True)
        row.prop(st, "rom_step")
        row.operator("mfb.expr_rom", icon="ANIM")
        row = layout.row(align=True)
        row.operator("mfb.expr_settings_file", text="Save Settings").save = True
        row.operator("mfb.expr_settings_file", text="Load Settings").save = False
        layout.prop(st, "file_path")
        row = layout.row(align=True)
        row.operator("mfb.expr_save_dna", icon="FILE_TICK")
        row.prop(st, "export_up", text="")
        row.operator("mfb.expr_export_fbx", icon="EXPORT")
        layout.operator("mfb.dna_upgrade", text="Upgrade MetaHuman DNA File", icon="FILE_REFRESH")


CLASSES = (MFB_ExprItem, MFB_Bookmark, MFB_ExprState, MFB_OT_expr_load, MFB_OT_expr_refresh, MFB_OT_expr_preview,
           MFB_OT_expr_neutral, MFB_OT_expr_game_lod_preview, MFB_OT_expr_sculpt, MFB_OT_expr_apply_sculpt,
           MFB_OT_expr_apply_mesh, MFB_OT_expr_mirror, MFB_OT_expr_apply_collection, MFB_OT_expr_neutral_from_mesh,
           MFB_OT_expr_previews, MFB_OT_expr_delete_previews, MFB_OT_expr_branch, MFB_OT_expr_lock,
           MFB_OT_expr_keep_overlaps,
           MFB_OT_expr_apply_neutral, MFB_OT_expr_match_joints, MFB_OT_expr_copy_joints, MFB_OT_expr_apply_skin,
           MFB_OT_expr_bookmark, MFB_OT_expr_bookmark_file, MFB_OT_expr_rom, MFB_OT_expr_settings_file,
           MFB_OT_expr_save_dna, MFB_OT_expr_export_fbx, MFB_UL_expressions, MFB_UL_bookmarks, MFB_PT_expression,
           MFB_PT_expression_helpers)


@bpy.app.handlers.persistent
def _on_load(*_args) -> None:
    """A scene saved by 1.0.9 with Keep Neck Seam off gets Neck on Free, unless Neck was chosen since."""
    for scene in bpy.data.scenes:
        st = scene.mfb_expr
        if st.is_property_set("keep_neck_seam"):
            if not st.keep_neck_seam and not st.is_property_set("neck"):
                st.neck = "FREE"
            st.property_unset("keep_neck_seam")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_expr = PointerProperty(type=MFB_ExprState)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    bpy.app.timers.register(_on_load, first_interval=0.0)       # the file open now: bpy.data can't be read in here


def unregister():
    if bpy.app.timers.is_registered(_on_load):
        bpy.app.timers.unregister(_on_load)
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    _overlaps.clear()
    _graphs.clear()
    del bpy.types.Scene.mfb_expr
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Expression Transfer (#92): copy the expressions sculpted on one MetaHuman to another, fitted to its face.

A sub-panel of the Expression Editor. The source character's movement in each expression is read from its working
DNA (RigLogic's joints and blend shapes, core/wrap.posed), carried onto the editor's character by core/transfer and
applied there as Mirror applies its shapes: as a measured movement, its joints kept or the source's copied, the
shape making up the rest, propagated to the correctives as the editor's Propagation says.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty

from ..core import dna_edit as E
from ..core import expression as X
from ..core import transfer as TR
from ..core.riglogic import RigLogic
from ..core.wrap import posed
from . import expression_ui as XU
from . import pose_ui

_surfaces: dict = {}        # a head topology's key (XU._topology_key): its core.transfer.Surface


def _source_poll(self, obj) -> bool:
    return obj.type == "ARMATURE" and bool(obj.get("mfb_head_dna"))


class MFB_TransferState(bpy.types.PropertyGroup):
    source: PointerProperty(type=bpy.types.Object, name="From", poll=_source_poll,
                            description="The character to copy expressions from: its Head Rig. Its head needs the "
                                        "same topology as this one's: MetaHumans of the same version share it")
    adapt: EnumProperty(name="Fit", default=TR.TURN_SCALE, description="How each vertex's movement is fitted to "
                        "this face", items=(
                            (TR.TURN_SCALE, "Turn and Scale", "Turn the movement with the skin's direction and scale "
                                                              "it by the size of the face around it"),
                            (TR.TURN, "Turn Only", "Turn the movement with the skin's direction, at its own size"),
                            (TR.SCALE, "Scale Only", "Scale the movement by the size of the face around it, in its "
                                                     "own direction"),
                            (TR.AS_IS, "As Is", "Copy the movement as it is, in millimetres")))
    strength: FloatProperty(name="Strength", default=1.0, min=0.01, max=2.0, soft_max=1.0,
                            description="How much of the source's movement this face gets")
    joints: BoolProperty(name="Copy Joints", default=True,
                         description="Copy the source's joint movement for each expression (its translations scaled "
                                     "to this face's size), the shape making up the rest. Off: this face's joints "
                                     "stay as they are and the shape makes up the whole difference")


def _ts(context):
    return context.scene.mfb_transfer


def _surface(dna, mi: int) -> TR.Surface:
    m = dna.meshes[mi]
    key = XU._topology_key(m)
    if key not in _surfaces:
        _surfaces[key] = TR.Surface(TR.faces_as_positions(m.faces, m.layout_positions), len(m.positions))
    return _surfaces[key]


def _by_name(graph) -> dict[str, int]:
    return {e.name: c for c, e in graph.items()}


def _mismatch(src, src_dna, dna, mi: int) -> str:
    """Why `src`'s head can't give expressions to the editor's head (mesh `mi` of `dna`), or ""."""
    if src_dna.definition.raw_control_names != dna.definition.raw_control_names:
        return f"{src.name} has other face controls than this character: pick a MetaHuman of the same version"
    if len(src_dna.meshes or ()) <= mi or src_dna.meshes[mi] is None \
            or src_dna.definition.mesh_names[mi] != dna.definition.mesh_names[mi]:
        return f"{src.name}'s DNA has no {dna.definition.mesh_names[mi]}"
    a, b = src_dna.meshes[mi], dna.meshes[mi]
    if len(a.positions) != len(b.positions) or XU._topology_key(a) != XU._topology_key(b):
        return (f"The head of {src.name} has another topology ({len(a.positions)} vertices, this one "
                f"{len(b.positions)}): pick a MetaHuman of the same version")
    return ""


def _source_values(graph, c: int, names) -> dict[str, float] | None:
    """The source DNA's raw controls ({name: 1}) that pose expression c, or None when raw controls can't."""
    raw = X.raw_inputs(graph, c, len(names))
    return None if raw is None else {names[i]: 1.0 for i in raw}


def _pairs(src_graph, graph, found: list[int], names, locked: set) -> tuple[list[tuple[int, int]], list[str]]:
    """[(source control, this face's control)] for the source expressions `found`, matched by name, and why the
    others are left out."""
    here = _by_name(graph)
    pairs, notes = [], []
    for c in found:
        name = src_graph[c].name
        d = here.get(name)
        if d is None:
            notes.append(f"this character has no {name}")
        elif d in locked:
            notes.append(f"{name} is locked")
        elif _source_values(src_graph, c, names) is None or X.raw_inputs(graph, d, len(names)) is None:
            notes.append(XU._unposeable(name))
        else:
            pairs.append((c, d))
    return pairs, notes


def _targets(context, arm, src, pairs, bare: set) -> tuple[dict[int, np.ndarray], dict[str, int]]:
    """({this face's control: the world-space shape to give it}, {expression: triangles the transfer turns inside
    out that the source's doesn't}). This face's neutral is measured as Mirror measures it (the face must be at rest
    with every expression at 0); the source's movement comes from its DNA. Run inside XU._skinning_only. Leaves the
    face posed: the caller puts it back."""
    ts = _ts(context)
    dna = XU._dna(arm)
    head, mi, why = XU._target_head(arm)
    if head is None:
        raise XU._Refused(why)
    from . import fit_report as FR
    why = FR.not_shown(context, head)
    if why:
        raise XU._Refused(why)
    neutral = XU._measure(context, arm, dna, head, mi, {}, "the neutral", bare)
    off = XU._off_rest_mm(arm, dna, head, neutral)
    if off > XU.AT_REST_MM:
        raise XU._Refused(f"The face of {arm.name} isn't at rest with every expression at 0 ({off:.2f} mm off): a "
                          f"turned head or neck, perhaps. Clear the pose of its head and neck bones (Pose > Clear "
                          f"Transform) and transfer again")
    src_dna = pose_ui.working_dna(src, "head")
    src_graph = X.expression_graph(src_dna)
    names = src_dna.definition.raw_control_names
    surface = _surface(dna, mi)
    space = XU._space(src, src_dna)
    logic = RigLogic(src_dna)
    src_neutral = XU._to_blender(space, posed(src_dna, mi, {}, logic))
    unit = XU._mm_per_unit(src, src_dna) / XU._mm_per_unit(arm, dna)
    out, bad = {}, {}
    for s, d in pairs:
        src_posed = XU._to_blender(space, posed(src_dna, mi, _source_values(src_graph, s, names), logic))
        move = TR.transfer(surface, src_neutral, src_posed - src_neutral, neutral, ts.adapt, ts.strength, unit)
        n = TR.made_inside_out(surface, src_neutral, src_posed, neutral, neutral + move)
        if n:
            bad[src_graph[s].name] = n
        out[d] = XU._world(head, neutral + move)
    return out, bad


def _joint_copier(src, arm, pairs):
    """before(dna, c) for XU._apply_and_commit: gives expression c the source's joint deltas, each joint by name, the
    translations scaled by the faces' size ratio (its DNA units included), the rotations to this DNA's unit."""
    src_dna = pose_ui.working_dna(src, "head")
    dna = XU._dna(arm)
    _, mi, _ = XU._target_head(arm, shapes=False)
    ratio = TR.size_ratio(src_dna.meshes[mi].positions, dna.meshes[mi].positions)
    radians = {"degrees": np.pi / 180.0, "radians": 1.0}
    rotation = radians.get(src_dna.descriptor.rotation_unit, 1.0) / radians.get(dna.descriptor.rotation_unit, 1.0)
    here = {n: j for j, n in enumerate(dna.definition.joint_names)}
    joints = {j: here[n] for j, n in enumerate(src_dna.definition.joint_names) if n in here}
    source_of = {d: s for s, d in pairs}

    def before(dna, c):
        E.set_joint_column(dna, c, TR.joint_column(E.joint_column(src_dna, source_of[c]), joints, ratio, rotation))
    return before


class MFB_OT_expr_transfer(XU._ExprOp):
    """Copy the selected expression from the character picked under From onto this one, fitted to this face: its
    movement turned with the skin and scaled to the face's size, as Fit says. The combinations are kept or carried
    as Propagation says"""
    bl_idname = "mfb.expr_transfer"
    bl_label = "Transfer"

    every: BoolProperty(name="All Changed", description="Transfer every expression of the source whose shape differs "
                                                        "from the DNA it was assembled from", options={"SKIP_SAVE"})

    def execute(self, context):
        st, ts = XU._st(context), _ts(context)
        arm = XU._arm(context)
        src = ts.source
        why = XU._not_measurable(context, arm)
        head, mi, why2 = XU._target_head(arm)
        why = why or why2
        e = XU._current(context)
        if not why and src is None:
            why = "Pick the character to copy from, under From"
        if not why and src == arm:
            why = f"{src.name} is this character: pick another one under From"
        if not why and not self.every and e is None:
            why = "Select an expression in the list"
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        dna = XU._dna(arm)
        try:
            src_dna = pose_ui.working_dna(src, "head")
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Can't read the DNA of {src.name}: {exc}")
            return {"CANCELLED"}
        why = _mismatch(src, src_dna, dna, mi)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        graph, src_graph = X.expression_graph(dna), X.expression_graph(src_dna)
        names = dna.definition.raw_control_names
        if self.every:
            found = XU._changed_expressions(src, src_dna, mi, src_graph)
            if found is None:
                self.report({"ERROR"}, f"Can't read the DNA {src.name} was assembled from, to see what changed: put "
                                       f"the original file back at {XU._original_path(src)}")
                return {"CANCELLED"}
            if not found:
                self.report({"ERROR"}, f"No expression of {src.name} was changed")
                return {"CANCELLED"}
        else:
            c = _by_name(src_graph).get(e.name)
            if c is None:
                self.report({"ERROR"}, f"{src.name} has no {e.name}")
                return {"CANCELLED"}
            found = [c]
        locked = {x.control for x in st.expressions if x.locked}
        pairs, notes = _pairs(src_graph, graph, found, names, locked)
        if not pairs:
            self.report({"ERROR"}, f"Nothing to transfer: {notes[0]}" if len(found) == 1 else
                        f"Nothing to transfer: the {len(found)} changed expressions are locked here, missing, or raw "
                        f"controls can't pose them")
            return {"CANCELLED"}

        def message(done, changed):
            what = (f"Transferred {graph[done[0]].name} from {src.name}" if len(done) == 1
                    else f"Transferred {len(done)} expressions from {src.name}")
            return f"{what}; propagated to {len(changed)} correctives"
        XU._end_game_preview(self, arm)             # only now: a refusal above leaves the preview on
        pose, bare = XU._pose_state(arm), set()
        with XU._skinning_only(head):               # measured and applied as the DNA moves the head
            try:
                targets, bad = _targets(context, arm, src, pairs, bare)
            except BaseException as exc:            # the face goes back to its pose, whatever failed
                XU._put_pose_state(arm, pose)
                if not isinstance(exc, XU._Refused):
                    raise
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            todo = X.apply_order(graph, list(targets), len(names))
            before = _joint_copier(src, arm, pairs) if ts.joints else None
            try:
                XU._apply_and_commit(context, arm, todo, targets, message, pose=pose, bare=bare, as_dna=True,
                                     before=before)
            except XU._Refused as exc:              # _apply_and_commit gave everything back
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        XU._warn_unchecked(self, bare)
        if bad:
            worst = sorted(bad.items(), key=lambda kv: -kv[1])
            self.report({"WARNING"}, f"Check {', '.join(n for n, _ in worst[:3])}"
                                     f"{f' and {len(worst) - 3} more' if len(worst) > 3 else ''}: the transfer turns "
                                     f"skin inside out there ({worst[0][1]} triangles in {worst[0][0]}), where "
                                     f"{src.name}'s doesn't. Lower Strength, or fix it with Sculpt Expression")
        if self.every and notes:
            self.report({"WARNING"}, f"{len(notes)} left out: {notes[0]}{' and more' if len(notes) > 1 else ''}")
        return {"FINISHED"}


class MFB_PT_expression_transfer(bpy.types.Panel):
    bl_label = "Expression Transfer"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None and XU._st(context).mode == "EXPRESSION"

    def draw(self, context):
        layout, ts = self.layout, _ts(context)
        layout.prop(ts, "source")
        layout.prop(ts, "adapt")
        layout.prop(ts, "strength", slider=True)
        layout.prop(ts, "joints")
        row = layout.row(align=True)
        row.operator("mfb.expr_transfer", text="Transfer", icon="PASTEDOWN")
        row.operator("mfb.expr_transfer", text="Transfer All Changed").every = True


CLASSES = (MFB_TransferState, MFB_OT_expr_transfer, MFB_PT_expression_transfer)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_transfer = PointerProperty(type=MFB_TransferState)


def unregister():
    _surfaces.clear()
    del bpy.types.Scene.mfb_transfer
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

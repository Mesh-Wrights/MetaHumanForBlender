"""Pose Stress Test (Expression Editor, its own sub-panel): run the face and the body through the rig's poses and list
those where the skin breaks, the worst first (core/stress.py).

The test reads the character's DNA, not the scene: the face's working DNA, and the body's, as the Expression and
Pose Editors have left them. Each is compared with a reference, the DNA the character was assembled from (before its
first edit) unless another is picked, so the stretching a MetaHuman does by design isn't reported. Clicking a line
shows its pose on the character (the face from its raw controls, in Raw mode; a joint pose by turning its driver
joints) and, with **Colour Problems**, colours what breaks on the LOD 0 head or body mesh (`MFB Stress`, a point
colour attribute that Export to Unreal leaves out). **Rest Pose** puts the face's raw controls and the driver joints
back at rest and removes the colours.
"""
from __future__ import annotations

import json
import os
import time

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)

from mathutils import Quaternion

from . import ctx, rig
from . import expression_ui as XU
from . import meshio as MIO
from . import pose_ui
from ..core import stress as S
from ..dna.reader import read_dna

PARTS = {"FACE": ("head",), "BODY": ("body",), "BOTH": ("head", "body")}
PART_LABEL = {"head": "Face", "body": "Body"}
# (armature's owner key, part) -> (what it was made from, Tester); made again when any of that changes
_testers: dict[tuple, tuple[tuple, S.Tester]] = {}
_quiet = False                          # set while the list is filled: picking a line then shows nothing


class _Refused(Exception):
    """The test can't run, or a pose can't be shown; nothing was changed."""


def _st(context):
    return context.scene.mfb_stress


# --------------------------------------------------------------------------- what is tested


def _rig_of(arm, part: str):
    """The armature whose rig poses the part: the face's armature, or the body's (the same one with one skeleton)."""
    return arm if part == "head" else XU._body_owner(arm)


def _edited(arm, part: str):
    """(the part's DNA as it is now, its file), or raises _Refused."""
    if part == "head":
        return XU._dna(arm), rig.head_dna_path(arm)
    owner = XU._body_owner(arm)
    if owner is None:
        raise _Refused(f"{arm.name} has no body: it was assembled as a head alone")
    dna = XU._body_dna(arm)
    if dna is None:
        raise _Refused(f"Can't read the body DNA of {owner.name}, {XU._body_path(arm)}: put the file back")
    return dna, XU._body_path(arm)


def reference_path(st, arm, part: str) -> str:
    """The DNA file the part is compared with: the one picked under Compare With, else the one the character had
    before its first edit (pose_ui.ORIGINAL_PROP), else "" (no edits yet)."""
    picked = st.head_reference if part == "head" else st.body_reference
    if picked:
        return bpy.path.abspath(picked)
    owner = _rig_of(arm, part)
    return (owner.get(pose_ui.ORIGINAL_PROP.format(kind=part)) or "") if owner is not None else ""


def mesh_index(dna, part: str) -> int:
    """The DNA's LOD 0 skin mesh of the part (`head_lod0_mesh`, `body_lod0_mesh`), or raises _Refused."""
    names = dna.definition.mesh_names
    for k in dna.definition.lod_meshes.for_lod(0):
        if names[int(k)].startswith(f"{part}_") and dna.meshes[int(k)] is not None:
            return int(k)
    raise _Refused(f"The {PART_LABEL[part].lower()} DNA has no LOD 0 {part} mesh")


def tester(arm, part: str, reference: str, factor: float) -> S.Tester:
    """The Tester for a part against a reference file, made again when the DNA, the reference or the limit changed
    since the last one. Raises _Refused."""
    dna, path = _edited(arm, part)
    if not reference:
        raise _Refused(f"{arm.name}'s {PART_LABEL[part].lower()} has no edits yet, so there is nothing to compare it "
                       f"with: pick a DNA under Compare With to test it against that one")
    if not os.path.isfile(reference):
        raise _Refused(f"Can't find {reference}, the DNA to compare the {PART_LABEL[part].lower()} with: put it back, "
                       f"or pick another under Compare With")
    stamp = os.stat(reference)
    made = (id(dna), path, pose_ui.commits, reference, stamp.st_size, stamp.st_mtime_ns, float(factor))
    key = (rig.owner_key(arm), part)
    cached = _testers.get(key)
    if cached is not None and cached[0] == made:
        return cached[1]
    try:
        ref = read_dna(reference)
    except (OSError, ValueError) as exc:
        raise _Refused(f"Can't read {reference}: {exc}") from exc
    try:
        t = S.Tester(dna, mesh_index(dna, part), ref, factor)
    except ValueError as exc:
        raise _Refused(f"{os.path.basename(reference)} can't be compared with the {PART_LABEL[part].lower()}: its "
                       f"{part} mesh has another topology") from exc
    _testers[key] = (made, t)
    return t


def kinds(st, part: str) -> tuple[str, ...]:
    """The kinds of pose to test on a part: a body has joint poses only."""
    picked = tuple(k for k, on in ((S.EXPRESSION, st.expressions), (S.COMBINATION, st.combinations),
                                   (S.JOINT_POSE, st.joint_poses)) if on)
    return picked if part == "head" else tuple(k for k in picked if k == S.JOINT_POSE)


# --------------------------------------------------------------------------- showing a pose


def _rest_drivers(arm, dna) -> None:
    """Turn the joints RigLogic reads as quaternions back to their rest rotation (their location and scale stay)."""
    for joint in {n.rpartition(".")[0] for n in dna.definition.raw_control_names
                  if n.rpartition(".")[2] in ("qx", "qy", "qz", "qw")}:
        pb = arm.pose.bones.get(joint)
        if pb is None:
            continue
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        elif pb.rotation_mode == "AXIS_ANGLE":
            pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        else:
            pb.rotation_euler = (0.0, 0.0, 0.0)


def _turn_drivers(arm, dna, raw) -> None:
    """Turn driver joints to a joint pose's quaternion parts ((raw control, value))."""
    names = dna.definition.raw_control_names
    quats: dict[str, list[float]] = {}
    for i, v in raw:
        joint, _, part = names[i].rpartition(".")
        quats.setdefault(joint, [0.0, 0.0, 0.0, 1.0])["xyzw".index(part[1])] = v
    for joint, (x, y, z, w) in quats.items():
        pb = arm.pose.bones.get(joint)
        if pb is not None:
            rig.set_rotation(pb, Quaternion((w, x, y, z)))


def _held(arm) -> str:
    """Why the rigs can't be posed now, or ""."""
    for part in ("head", "body"):
        owner = _rig_of(arm, part)
        if owner is not None and owner.get(rig.PROP_EDITING):
            return "Finish editing the pose in the Pose Editor first"
        if owner is not None and rig.baked(owner):
            return rig.baked_message(owner)
    return ""


def _skin_mesh(arm, part: str):
    """(the part's LOD 0 mesh object, "") or (None, why)."""
    if part == "head":
        head, _, why = XU._target_head(arm, shapes=False)
        return head, why
    from .penetration import _lod0
    owner = XU._body_owner(arm)
    body, why = _lod0([owner], "body") if owner is not None else (None, "")
    return body, why or ("" if body is not None else f"{arm.name} has no LOD 0 body mesh")


def remove_colours(me) -> None:
    """Remove the colour attribute the test made on a mesh (core.stress.owned_colours), and its record: no other."""
    if me.get(S.PROP_COLOURS) is None:
        return
    attr = S.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    del me[S.PROP_COLOURS]
    me.pop(S.PROP_COLOURS_SUM, None)
    me.update()


def _paint(obj, marks) -> None:
    from ..core.fit import colours_digest
    me = obj.data
    remove_colours(me)
    attr = me.color_attributes.new(S.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    me[S.PROP_COLOURS] = attr.name
    MIO.set_colours(attr, S.colours(marks))
    me[S.PROP_COLOURS_SUM] = colours_digest(attr)
    me.color_attributes.active_color = attr
    me.update()


def _unpaint(arm) -> None:
    for part in ("head", "body"):
        obj, _ = _skin_mesh(arm, part)
        if obj is not None:
            remove_colours(obj.data)


def show(context, item) -> str:
    """Put the character in a listed pose and colour what breaks. Returns the status line; raises _Refused."""
    st = _st(context)
    arm = st.armature
    if arm is None or arm.type != "ARMATURE" or not arm.get("mfb_head_dna"):
        raise _Refused("The character tested is gone: run the test again")
    why = _held(arm)
    if why:
        raise _Refused(why)
    part = item.part
    head_dna = XU._dna(arm)
    owner = _rig_of(arm, part)
    if owner is None:
        raise _Refused(f"{arm.name} has no body any more: run the test again")
    dna, _ = _edited(arm, part)
    at = {n: i for i, n in enumerate(dna.definition.raw_control_names)}
    wanted = json.loads(item.raw)
    if any(n not in at for n, _ in wanted):         # by name: another version of the DNA numbers its controls anew
        raise _Refused("The DNA changed since the test: run it again")
    raw = tuple((at[n], float(v)) for n, v in wanted)
    pose = S.Pose(item.name, item.kind, raw)
    _rest_drivers(arm, head_dna)
    body = XU._body_owner(arm)
    if body is not None:
        _rest_drivers(body, _edited(arm, "body")[0])
    names = dna.definition.raw_control_names
    if pose.kind == S.JOINT_POSE:
        XU._show_raw(arm, {})
        _turn_drivers(owner, dna, raw)
    else:
        XU._show_raw(arm, {rig.raw_attr_name(names[i]): v for i, v in raw})
    for a in {arm, owner}:
        rig.update_rig(a, force=True)
    context.view_layer.update()
    ctx.redraw_3d_views()
    text = f"{PART_LABEL[part]}: {pose.name}"
    _unpaint(arm)
    if not st.colours:
        return text
    obj, why = _skin_mesh(arm, part)
    if obj is None:
        return f"{text} (not coloured: {why})"
    t = tester(arm, part, reference_path(st, arm, part), st.factor)
    result = t.measure(pose, marks=True)
    if len(obj.data.vertices) != len(result.marks):
        return f"{text} (not coloured: {obj.name} has another vertex count than its DNA mesh)"
    _paint(obj, result.marks)
    return f"{text}: {result.summary() or 'no problem any more'}"


def _on_pick(self, context) -> None:
    if _quiet or not (0 <= self.index < len(self.results)):
        return
    try:
        self.status = show(context, self.results[self.index])
    except (_Refused, OSError) as exc:              # the DNA file may be gone
        self.status = str(exc)


# --------------------------------------------------------------------------- state


class MFB_StressItem(bpy.types.PropertyGroup):
    name: StringProperty()
    part: StringProperty()          # "head" or "body"
    kind: StringProperty()          # core.stress KINDS
    summary: StringProperty()
    problems: IntProperty()
    raw: StringProperty()           # JSON [[raw control's name, value], ...]


class MFB_StressState(bpy.types.PropertyGroup):
    test: EnumProperty(name="Test", items=[("FACE", "Face", "The face's poses"),
                                           ("BODY", "Body", "The body's joint poses"),
                                           ("BOTH", "Both", "The face's and the body's poses")], default="FACE")
    expressions: BoolProperty(name="Expressions", default=True,
                              description="Each expression of the face at full strength, alone")
    combinations: BoolProperty(name="Combinations", default=True,
                               description="Each pair or group of expressions the face has a combination shape for, "
                                           "together")
    joint_poses: BoolProperty(name="Joint Poses", default=True,
                              description="Each pose of the Pose Editor: the neck for the face, the arms, legs, "
                                          "spine and fingers for the body")
    factor: FloatProperty(name="Limit", default=S.DEFAULT_FACTOR, min=1.1, max=10.0, step=10, precision=2,
                          description="How much worse than the reference counts as broken: an edge stretched this "
                                      "many times longer than the reference makes it, or a triangle this many times "
                                      "smaller squared. Higher reports less")
    head_reference: StringProperty(name="Face Reference", subtype="FILE_PATH",
                                   description="The face DNA to compare with. Empty: the one the character had "
                                               "before its first edit")
    body_reference: StringProperty(name="Body Reference", subtype="FILE_PATH",
                                   description="The body DNA to compare with. Empty: the one the character had "
                                               "before its first edit")
    colours: BoolProperty(name="Colour Problems", default=True,
                          description="Colour what breaks on the mesh when a pose is shown: orange stretched, blue "
                                      "crushed, magenta inside out (Solid shading, Color > Attribute)")
    results: CollectionProperty(type=MFB_StressItem)
    index: IntProperty(default=-1, update=_on_pick)
    armature: PointerProperty(type=bpy.types.Object)
    tested: StringProperty()        # JSON {part: DNA file tested}: the list is stale once one changes
    status: StringProperty()


# --------------------------------------------------------------------------- operators


class MFB_OT_stress_run(bpy.types.Operator):
    """Pose the face and the body in each pose picked and list the ones where the skin is stretched, crushed or
    turned inside out more than in the reference, the worst first"""
    bl_idname = "mfb.stress_run"
    bl_label = "Run Test"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        global _quiet
        st, arm = _st(context), XU._arm(context)
        try:
            jobs = []
            for part in PARTS[st.test]:
                what = kinds(st, part)
                if not what:
                    raise _Refused("Pick a kind of pose to test" if part == "head" else
                                   "The body has joint poses only: turn on Joint Poses")
                t = tester(arm, part, reference_path(st, arm, part), st.factor)
                jobs.append((part, t, S.poses(t.edited.dna, what)))
        except _Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        wm, total, done = context.window_manager, sum(len(p) for _, _, p in jobs), 0
        start = time.perf_counter()
        found = []
        wm.progress_begin(0, max(total, 1))
        try:
            for part, t, poses in jobs:
                found += [(part, r) for r in t.run(poses, lambda i, n, d=done: wm.progress_update(d + i))]
                done += len(poses)
        finally:
            wm.progress_end()
        found.sort(key=lambda pr: (-pr[1].counts.get(S.INSIDE_OUT, 0), -pr[1].problems, -pr[1].stretch))
        names = {part: t.edited.dna.definition.raw_control_names for part, t, _ in jobs}
        _quiet = True
        try:
            st.results.clear()
            for part, r in found:
                item = st.results.add()
                item.name, item.part, item.kind = r.pose.name, part, r.pose.kind
                item.summary, item.problems = r.summary(), r.problems
                item.raw = json.dumps([[names[part][i], v] for i, v in r.pose.raw])
            st.index = -1
        finally:
            _quiet = False
        st.armature = arm
        st.tested = json.dumps({part: _edited(arm, part)[1] for part, _, _ in jobs})
        secs = time.perf_counter() - start
        parts = " and ".join(PART_LABEL[p].lower() for p, _, _ in jobs)
        st.status = (f"{len(found)} of {total} {parts} poses break the skin more than the reference "
                     f"({secs:.0f} s): click one to see it" if found else
                     f"None of {total} {parts} poses breaks the skin more than the reference ({secs:.0f} s)")
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_stress_rest(bpy.types.Operator):
    """Put the face's raw controls and the driver joints back at rest, and remove the test's colours"""
    bl_idname = "mfb.stress_rest"
    bl_label = "Rest Pose"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        global _quiet
        st, arm = _st(context), XU._arm(context)
        why = _held(arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        _rest_drivers(arm, XU._dna(arm))
        body = XU._body_owner(arm)
        body_dna = XU._body_dna(arm) if body is not None else None
        if body_dna is not None:
            _rest_drivers(body, body_dna)
        XU._show_raw(arm, {})
        if body is not None and body != arm:
            rig.update_rig(body, force=True)
        _unpaint(arm)
        context.view_layer.update()
        ctx.redraw_3d_views()
        _quiet = True
        try:
            st.index = -1
        finally:
            _quiet = False
        st.status = "Back at rest"
        return {"FINISHED"}


class MFB_UL_stress(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        if _st(context).test == "BOTH":
            row.label(text=PART_LABEL.get(item.part, item.part))
        row.label(text=item.name, icon="ERROR")
        row.label(text=item.summary)


def stale(context, st, arm) -> str:
    """Why the list doesn't show this character as it is now, or ""."""
    if not st.results:
        return ""
    if st.armature != arm:
        return f"The list is for {st.armature.name if st.armature else 'a character that is gone'}"
    try:
        tested = json.loads(st.tested or "{}")
    except ValueError:
        tested = {}
    for part, path in tested.items():
        now = rig.head_dna_path(arm) if part == "head" else XU._body_path(arm)
        if now != path:
            return f"The {PART_LABEL.get(part, part).lower()} changed since the test: run it again"
    return ""


class MFB_PT_stress(bpy.types.Panel):
    bl_label = "Pose Stress Test"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def draw(self, context):
        st, arm = _st(context), XU._arm(context)
        layout = self.layout
        layout.row(align=True).prop(st, "test", expand=True)
        row = layout.row(align=True)
        row.prop(st, "expressions", toggle=True)
        row.prop(st, "combinations", toggle=True)
        row.prop(st, "joint_poses", toggle=True)
        col = layout.column(align=True)
        col.label(text="Compare With (empty: before your edits)")
        if st.test in ("FACE", "BOTH"):
            col.prop(st, "head_reference", text="Face")
        if st.test in ("BODY", "BOTH"):
            col.prop(st, "body_reference", text="Body")
        row = layout.row(align=True)
        row.prop(st, "factor")
        row.prop(st, "colours")
        row = layout.row(align=True)
        row.operator("mfb.stress_run", icon="PLAY")
        row.operator("mfb.stress_rest", icon="LOOP_BACK")
        if st.status:
            layout.label(text=st.status, icon="INFO")
        why = stale(context, st, arm)
        if why:
            layout.label(text=why, icon="ERROR")
        if st.results:
            layout.template_list("MFB_UL_stress", "", st, "results", st, "index", rows=6)


CLASSES = (MFB_StressItem, MFB_StressState, MFB_OT_stress_run, MFB_OT_stress_rest, MFB_UL_stress, MFB_PT_stress)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_stress = PointerProperty(type=MFB_StressState)


def unregister():
    _testers.clear()
    del bpy.types.Scene.mfb_stress
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

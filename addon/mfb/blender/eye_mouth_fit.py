"""Eyes and Mouth Fit Check (Expression Editor, Neutral Pose tab): how the lids sit on the eyeballs and the lips over
the teeth, and Fit Lids.

Check Eyes and Mouth measures the head's working DNA (core.eye_mouth_fit.check) at rest and in the blink, look and
lip poses, against a reference: the DNA the head was assembled from, or one picked. The list shows, per lid and per
lip, the worst gap and the worst overlap beyond the reference's, with the pose. Clicking a line shows that pose on the
face and colours the head (MFB Eyes and Mouth Fit: blue a gap, red an overlap; Export to Unreal leaves it out).
Fit Lids gives the lids the reference's clearance at rest (core.eye_mouth_fit.fit_lids) and applies the result as a
neutral edit (Apply Neutral, its settings as they are): the joints and lower LODs follow, the eyeballs stay, the
lashes, the eye shell and the eye edge follow the skin. One undo step takes it back.
"""
from __future__ import annotations

import os
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import ctx, pose_ui, rig
from . import expression_ui as XU
from . import meshio as MIO
from ..core import eye_mouth_fit as F
from ..core import wrap as W
from ..core.fit import colours_digest
from ..dna.reader import read_dna

UNAPPLIED_MM = 0.01         # the head's Basis this far from its DNA's neutral has an edit not applied


def _st(context):
    return context.scene.mfb_eye_mouth


# --------------------------------------------------------------------------- what is measured


_references: dict[str, tuple[tuple, object]] = {}     # path: ((size, mtime), DNA)
_reports: dict[str, tuple[tuple, F.Report]] = {}      # armature key: ((DNA, commits, reference), the last report)


def reference_path(st, arm) -> str:
    """The reference DNA file: the one picked, else the one the head was assembled from."""
    return bpy.path.abspath(st.reference) if st.reference else XU._original_path(arm)


def _reference(path: str):
    """The reference DNA read from `path`, kept while the file doesn't change. Raises XU._Refused."""
    if not path or not os.path.isfile(path):
        raise XU._Refused(f"Can't find {path or 'the DNA the head was assembled from'}, the DNA to compare with: "
                          f"put it back, or pick another as Reference")
    stamp = os.stat(path)
    key = (stamp.st_size, stamp.st_mtime_ns)
    hit = _references.get(path)
    if hit is None or hit[0] != key:
        try:
            ref = read_dna(path)
        except (OSError, ValueError) as exc:
            raise XU._Refused(f"Can't read {path}: {exc}") from exc
        if ref.definition is None or not ref.meshes:
            raise XU._Refused(f"{os.path.basename(path)} has no meshes to compare with")
        _references.clear()                              # one is enough: a DNA takes some 100 MB
        hit = _references[path] = (key, ref)
    return hit[1]


def _head(arm):
    """(head LOD 0 object, its mesh index), or raises XU._Refused."""
    head, mi, why = XU._target_head(arm, shapes=False)
    if head is None:
        raise XU._Refused(why)
    if head.mode == "EDIT" or head.data.is_editmode:
        raise XU._Refused(f"{head.name} is in Edit Mode: switch to Object Mode first")
    return head, mi


def unapplied_mm(arm, dna, head, mi: int) -> float:
    """How far (mm) the head's Basis is from its DNA's neutral: an edit not applied yet."""
    space = XU._space(arm, dna)
    stored = np.asarray(dna.meshes[mi].positions, np.float64)
    return float(np.abs(XU._to_dna(space, XU._basis_coords(head)) - stored).max()) * F.mm_per_unit(dna)


def _owner_key(arm) -> str:
    return rig.owner_key(arm)


def run_check(context, arm) -> F.Report:
    """Measure the head of `arm` (see the module's docstring), keep the report, fill the list. Raises XU._Refused."""
    st = _st(context)
    head, mi = _head(arm)
    dna = XU._dna(arm)
    path = reference_path(st, arm)
    ref = _reference(path)
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        report = F.check(dna, mi, ref, progress=lambda share: wm.progress_update(int(100 * share)))
    except W.NotAHead as exc:
        raise XU._Refused(f"{head.name} isn't a MetaHuman head's LOD 0: {exc}") from exc
    except ValueError as exc:
        raise XU._Refused(f"{os.path.basename(path)} can't be compared with {head.name}: {exc}") from exc
    finally:
        wm.progress_end()
    _reports[_owner_key(arm)] = ((id(dna), pose_ui.commits, path), report)
    st.armature, st.reference_used = arm, path
    global _quiet
    _quiet = True
    try:
        st.results.clear()
        order = sorted(report.findings, key=lambda f: -f.mm)
        for f in order:
            item = st.results.add()
            item.part, item.kind, item.mm, item.pose = f.part, f.kind, f.mm, f.pose
        st.index = -1
    finally:
        _quiet = False
    return report


def summary(report: F.Report, tolerance: float, reference: str) -> str:
    """The status line for a report."""
    name = Path(reference).name
    bad = report.problems(tolerance)
    if bad:
        worst = max(bad, key=lambda f: f.mm)
        text = (f"{len(bad)} of {len(report.findings)} beyond {name} by more than {tolerance:.2f} mm, the worst: "
                f"{worst.part} {worst.kind} {worst.mm:.2f} mm in {worst.pose}")
    else:
        text = f"The lids and lips sit as in {name}, within {tolerance:.2f} mm, in {len(report.poses)} poses"
    if report.missing_parts:
        text += f". Not measured, the DNA lacks the eyeball or the teeth: {', '.join(report.missing_parts)}"
    if report.missing_poses:
        text += f". Poses left out, the DNA lacks their controls: {', '.join(report.missing_poses)}"
    return text


def _last(arm, dna) -> F.Report | None:
    """The last report of this head, if the DNA hasn't changed since."""
    hit = _reports.get(_owner_key(arm))
    if hit is None or hit[0][0] != id(dna) or hit[0][1] != pose_ui.commits:
        return None
    return hit[1]


def _outdated(arm) -> str:
    """Why the list may not show the head as it is now, or "". For drawing the panel: it reads no file, which takes a
    moment and may have moved."""
    if not pose_ui.has_working_dna(arm, "head") or _owner_key(arm) not in _reports:
        return "From before the file was opened: check again"
    return "" if _last(arm, XU._dna(arm)) is not None else "The DNA changed since the check: check again"


# --------------------------------------------------------------------------- showing a line


def remove_colours(me) -> None:
    """Remove the colour attribute the check made on a mesh (core.eye_mouth_fit.owned_colours), and its record: no
    other."""
    if me.get(F.PROP_COLOURS) is None:
        return
    attr = F.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    del me[F.PROP_COLOURS]
    me.pop(F.PROP_COLOURS_SUM, None)
    me.update()


def _paint(obj, rgba) -> None:
    me = obj.data
    remove_colours(me)
    attr = me.color_attributes.new(F.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    me[F.PROP_COLOURS] = attr.name
    MIO.set_colours(attr, rgba)
    me[F.PROP_COLOURS_SUM] = colours_digest(attr)
    me.color_attributes.active_color = attr
    me.update()


def show(context, item) -> str:
    """Put the face in a listed line's pose and colour the head. Returns the status line; raises XU._Refused."""
    st = _st(context)
    arm = st.armature
    if arm is None or arm.type != "ARMATURE" or not arm.get("mfb_head_dna"):
        raise XU._Refused("The head checked is gone: check again")
    pose = next((p for p in F.POSES if p.name == item.pose), None)
    text = f"{item.part}, {item.kind} {item.mm:.2f} mm in {item.pose}" if item.mm > 0 else \
        f"{item.part}: no {item.kind} beyond the reference"
    if arm.get(rig.PROP_EDITING) == "head":
        raise XU._Refused("Finish editing the pose in the Pose Editor first")
    if not rig.baked(arm):
        XU._show_raw(arm, {rig.raw_attr_name(n): 1.0 for n in pose.controls} if pose else {})
    head, _, why = XU._target_head(arm, shapes=False)
    if head is None:
        return f"{text} (not coloured: {why})"
    remove_colours(head.data)
    if not st.colours:
        return text
    report = _last(arm, XU._dna(arm))
    if report is None:
        return f"{text} (not coloured: the DNA changed since the check, check again)"
    ids, values = report.colours(item.pose)
    _paint(head, F.ramp(len(head.data.vertices), ids, values))
    ctx.redraw_3d_views()
    return text


_quiet = False                      # the list is being filled: a pick isn't the user's


def _on_pick(self, context) -> None:
    if _quiet or not (0 <= self.index < len(self.results)):
        return
    try:
        self.status = show(context, self.results[self.index])
    except (XU._Refused, OSError, ValueError) as exc:       # the DNA file may be gone
        self.status = str(exc)


# --------------------------------------------------------------------------- state


class MFB_EyeMouthItem(bpy.types.PropertyGroup):
    part: StringProperty()          # core.eye_mouth_fit.PARTS
    kind: StringProperty()          # GAP or OVERLAP
    mm: FloatProperty()             # beyond the reference's
    pose: StringProperty()


class MFB_EyeMouthState(bpy.types.PropertyGroup):
    reference: StringProperty(name="Reference", subtype="FILE_PATH",
                              description="The head DNA to compare with. Empty: the one the head was assembled from, "
                                          "before its first edit")
    tolerance: FloatProperty(name="Tolerance", default=F.TOLERANCE_MM, min=0.0, max=5.0, step=1, precision=2,
                             unit="NONE", description="A gap or an overlap this much (mm) beyond the reference's or "
                                                      "less is fine")
    colours: BoolProperty(name="Colour the Head", default=True,
                          description="When a line is clicked, colour the lids and lips in its pose: blue where they "
                                      "stand off further than the reference's, red where they go in deeper (Solid "
                                      "shading, Color > Attribute)")
    results: CollectionProperty(type=MFB_EyeMouthItem)
    index: IntProperty(default=-1, update=_on_pick)
    armature: PointerProperty(type=bpy.types.Object)
    reference_used: StringProperty()
    status: StringProperty()


# --------------------------------------------------------------------------- operators


class MFB_OT_eye_mouth_check(bpy.types.Operator):
    """Measure how the lids sit on the eyeballs and the lips over the teeth, at rest and in the blink, look and lip
    poses, against the reference DNA: the worst gap and overlap per lid and per lip, in mm"""
    bl_idname = "mfb.eye_mouth_check"
    bl_label = "Check Eyes and Mouth"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        st = _st(context)
        arm = XU._arm(context)
        try:
            report = run_check(context, arm)
            head, mi = _head(arm)
            off = unapplied_mm(arm, XU._dna(arm), head, mi)
        except (XU._Refused, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        remove_colours(head.data)
        st.status = summary(report, st.tolerance, st.reference_used)
        if off > UNAPPLIED_MM:
            self.report({"WARNING"}, f"{head.name}'s Basis has an edit not applied yet (up to {off:.2f} mm): the "
                                     f"check reads the DNA. Click Apply Neutral first to check it")
        self.report({"WARNING"} if report.problems(st.tolerance) else {"INFO"}, st.status)
        return {"FINISHED"}


def _no_carry(arm, mi: int):
    """What follows the head for Fit Lids: the lashes and the other small parts on the skin; the eyeballs and the
    teeth stay where they are, whatever Eyes and Teeth Follow says, or the eyeballs would move off the lids again."""
    def follow(dna, old, new, fixed, nearest):
        return W.followers(dna, mi, None, old, new, fixed, nearest, XU._rigid(arm, dna, mi), carry=False)
    return follow


class MFB_OT_eye_mouth_fit_lids(XU._ExprOp):
    """Fit the lids back onto the eyeballs: each part of a lid's edge gets the clearance the reference's has at rest,
    moved along the eyeball's radius, the skin around following. Applied as a neutral edit (Apply Neutral's settings):
    the joints and lower LODs follow, the eyeballs stay"""
    bl_idname = "mfb.eye_mouth_fit_lids"
    bl_label = "Fit Lids"

    def execute(self, context):
        st = _st(context)
        arm = XU._arm(context)
        try:
            head, mi = _head(arm)
            dna = XU._dna(arm)
            off = unapplied_mm(arm, dna, head, mi)
            if off > UNAPPLIED_MM:
                raise XU._Refused(f"{head.name}'s Basis has an edit not applied yet (up to {off:.2f} mm): click Apply "
                                  f"Neutral first, then Fit Lids")
            path = reference_path(st, arm)
            ref = _reference(path)
            try:
                fitted = F.fit_lids(dna, mi, ref)
            except W.NotAHead as exc:
                raise XU._Refused(f"{head.name} isn't a MetaHuman head's LOD 0: {exc}") from exc
            except ValueError as exc:
                raise XU._Refused(f"Can't fit the lids of {head.name} to {os.path.basename(path)}: {exc}") from exc
        except (XU._Refused, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        moved = max(fitted.moved_mm.values(), default=0.0)
        if moved < UNAPPLIED_MM:
            st.status = f"The lids already sit on the eyeballs as in {Path(path).name}: nothing moved"
            self.report({"INFO"}, st.status)
            return {"FINISHED"}
        space = XU._space(arm, dna)
        old = np.asarray(dna.meshes[mi].positions, np.float64)
        geometry = XU._Geometry([head])
        try:
            XU._set_basis(head, XU._basis_coords(head) + XU._to_blender(space, fitted.points - old))
        except BaseException:
            geometry.restore()
            raise
        bare = set()
        try:
            done = XU._apply_neutral(self, context, geometry, bare, follow=_no_carry(arm, mi))
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if done != {"FINISHED"}:
            geometry.restore()
            return done
        XU._warn_unchecked(self, bare)
        applied = XU._st(context).status
        moves = ", ".join(f"{k} up to {v:.2f} mm" for k, v in fitted.moved_mm.items() if v >= UNAPPLIED_MM)
        try:
            report = run_check(context, arm)
            check = summary(report, st.tolerance, st.reference_used)
        except XU._Refused as exc:
            check = f"Not checked again: {exc}"
        st.status = f"Lids fitted ({moves}). {check}"
        self.report({"INFO"}, f"{st.status}. {applied}")
        return {"FINISHED"}


class MFB_OT_eye_mouth_clear(bpy.types.Operator):
    """Take the colours off the head and put the face back to neutral"""
    bl_idname = "mfb.eye_mouth_clear"
    bl_label = "Clear"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        arm = XU._arm(context)
        head = XU._head_mesh(arm)
        if head is not None:
            remove_colours(head.data)
        if arm.get(rig.PROP_EDITING) != "head" and not rig.baked(arm):
            XU._show_raw(arm, {})
        st = _st(context)
        global _quiet
        _quiet = True
        try:
            st.index = -1
        finally:
            _quiet = False
        return {"FINISHED"}


class MFB_UL_eye_mouth(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        bad = item.mm > data.tolerance
        row = layout.row(align=True)
        row.label(text=f"{item.part.capitalize()}: {item.kind}", icon="ERROR" if bad else "CHECKMARK")
        row.label(text=f"{item.mm:.2f} mm, {item.pose}" if item.mm > 0 else "none")


class MFB_PT_eye_mouth_fit(bpy.types.Panel):
    bl_label = "Eyes and Mouth Fit"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None and XU._st(context).mode == "NEUTRAL"

    def draw(self, context):
        st = _st(context)
        layout = self.layout
        layout.prop(st, "reference")
        row = layout.row(align=True)
        row.prop(st, "tolerance", text="Tolerance (mm)")
        row.prop(st, "colours")
        layout.operator("mfb.eye_mouth_check", icon="VIEWZOOM")
        arm = XU._arm(context)
        if st.results and st.armature == arm:
            layout.template_list("MFB_UL_eye_mouth", "", st, "results", st, "index", rows=6)
            why = _outdated(arm)
            if why:
                layout.label(text=why, icon="ERROR")
        if st.status:
            layout.label(text=st.status, icon="INFO")
        row = layout.row(align=True)
        row.operator("mfb.eye_mouth_fit_lids", icon="CHECKMARK")
        row.operator("mfb.eye_mouth_clear", icon="LOOP_BACK")


CLASSES = (MFB_EyeMouthItem, MFB_EyeMouthState, MFB_OT_eye_mouth_check, MFB_OT_eye_mouth_fit_lids,
           MFB_OT_eye_mouth_clear, MFB_UL_eye_mouth, MFB_PT_eye_mouth_fit)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_eye_mouth = PointerProperty(type=MFB_EyeMouthState)


def unregister():
    _references.clear()
    _reports.clear()
    del bpy.types.Scene.mfb_eye_mouth
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

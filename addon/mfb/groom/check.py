"""Groom Check: find what will go wrong with a groom before Export Groom writes it.

Check, in the Groom Exporter, reads the ticked hair as the export would (as it shows at the current frame, but every
strand, and at rest where it moves with the skin, with the export's settings) and lists one line per check: an error,
a warning or fine (core/groom_check.py holds the rules, the messages, and which limits are Unreal's and which are our
advice). Select selects what a line is about: the hair
objects, and in Curves Sculpt Mode the strands it found. Hair the view layer doesn't evaluate (disabled in viewports,
or in an excluded collection) would be read without its modifiers: Check refuses it by name, as Export Groom does
(export.not_evaluated). A row whose hair was deleted since Refresh is taken off the list, not checked.

The skin: a hair's roots are measured against its Surface (the mesh it grows from), or without one against the
character's LOD 0 head and body. How deep strands go under the skin is measured against the character's LOD 0 head
and body when the hair belongs to a character (its Surface is one of the character's meshes, or it has no Surface
and the scene has a character), else against its Surface; core/penetration.py gives the signed distance, and the
open edges of the skin (the neck hole of a head alone) count neither way. Hair with neither is not measured.

Export Groom runs the same check, keeps the result for the panel and reports what it found as a warning. It never
stops an export: the export stops only where it always did. The check changes nothing in the scene; the lines are
kept on the scene (Scene.mfb_groom_check) until the next check, and the strands Select selects for this session.
"""
from __future__ import annotations

import textwrap
import uuid
from dataclasses import dataclass

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector

from ..core import groom_check as G
from . import export as gexport
from ..core import unreal_check as U
from ..blender import meshio as MIO, penetration as PEN
from ..blender.build import PROP_ROLE

# the strands of each line, by the check's token: {token: [{object: (strand indices, strands it had)}, ...]}
_STRANDS: dict[str, list[dict[str, tuple[np.ndarray, int]]]] = {}
_CHUNK = 20000                     # points measured between two progress updates


def limits_of(st) -> G.Limits:
    return G.Limits(root_mm=st.root_mm, short_root_mm=st.short_root_mm, under_mm=st.under_mm,
                    short_under_mm=st.short_under_mm, short_mm=st.short_mm, max_points=st.max_points)


# --------------------------------------------------------------------------- reading the hair


@dataclass
class _Hair:
    sizes: np.ndarray            # (C,) points per strand
    positions: np.ndarray        # (P, 3) world space, Blender units
    radius: np.ndarray | None    # (P,) without the object's scale; None without a radius attribute
    uv: str                      # where root UVs come from: "attribute", "surface" or ""


def read(obj, depsgraph) -> _Hair:
    """The hair as Export Groom reads it (export.read_hair): evaluated, in world space."""
    ev = obj.evaluated_get(depsgraph)
    c = ev.data
    n_curves, n_points = len(c.curves), len(c.points)
    offsets = np.zeros(n_curves + 1, np.int32)
    if n_curves:
        c.curve_offset_data.foreach_get("value", offsets)
    local = np.zeros(n_points * 3, np.float32)
    c.position_data.foreach_get("vector", local)
    mw = np.array(ev.matrix_world, np.float64)
    world = local.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    ra = c.attributes.get("radius")
    radius = None
    if ra is not None and ra.domain == "POINT" and ra.data_type == "FLOAT":
        radius = np.zeros(n_points, np.float32)
        ra.data.foreach_get("value", radius)
    sa = c.attributes.get("surface_uv_coordinate")
    uv = "attribute" if sa is not None and sa.domain == "CURVE" else ""
    surf = obj.data.surface
    if not uv and surf is not None and surf.type == "MESH":
        layers = surf.data.uv_layers
        name = obj.data.surface_uv_map or (layers.active.name if layers.active else "")
        uv = "surface" if name and layers.get(name) is not None else ""
    return _Hair(np.diff(offsets).astype(np.int64), world, radius, uv)


# --------------------------------------------------------------------------- the skin


def _character_skins(context, surface) -> list:
    """The character's LOD 0 body and head meshes: of the rig the surface belongs to, or, without a surface, of the
    character Export to Unreal takes. [] when there is none, or it can't be found."""
    rigs = []
    if surface is not None:
        if PROP_ROLE not in surface or surface.parent is None or surface.parent.type != "ARMATURE":
            return []
        head_rig = surface.parent
        rigs = [head_rig] + [r for r in PEN.bind.body_rigs(context.scene)
                             if r is not head_rig and head_rig in PEN._head_rigs(context, r)]
    else:
        from ..blender import unreal_check
        arm = unreal_check.panel_rig(context)[0]
        rigs = [arm] if arm is not None else []
    for arm in rigs:
        try:
            skins = PEN.skin_meshes(context, arm)
        except PEN.Refused:
            continue
        if surface is None or surface in skins:
            return skins
    return []


def skins_for(context, obj) -> tuple[list, list, str]:
    """(root skin, depth skin, why neither) for a hair object: the meshes its roots and its depth are measured
    against."""
    surf = obj.data.surface
    surface = surf if surf is not None and surf.type == "MESH" else None
    character = _character_skins(context, surface)
    root = [surface] if surface is not None else character
    depth = character or ([surface] if surface is not None else [])
    why = "" if root else "it has no Surface and the scene has no character: set the hair's Surface"
    return root, depth, why


def _label(objs) -> str:
    return U.names([o.name for o in objs])


class _RestSkin(PEN.SkinSurface):
    """The skin meshes at rest, as the export reads the hair that moves with them."""

    def __init__(self, context, skins):
        points, tris, groups, base = [], [], [], 0
        for g, o in enumerate(skins):
            m = np.array(o.matrix_world, np.float64)
            co = MIO.basis_positions(o.data, np.float64) @ m[:3, :3].T + m[:3, 3]
            o.data.calc_loop_triangles()
            t = MIO.triangles(o.data)
            points.append(co)
            tris.append((t[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else t) + base)
            groups.append(np.full(len(co), g))
            base += len(co)
        self.points, self.tris, self.groups = np.concatenate(points), np.concatenate(tris), np.concatenate(groups)
        if not len(self.tris):
            raise PEN.Refused(f"{', '.join(o.name for o in skins)} has no faces: nothing to check against")
        self.mm = PEN.mm_per_unit(context)


class _Measure:
    """Signed distances to the skins, each skin's surface made once, with the progress shown."""

    def __init__(self, context, total: int):
        self.context = context
        self.surfaces: dict[tuple, PEN.SkinSurface] = {}
        self.rest = False                   # measure against the skin at rest, not as it shows
        self.wm = context.window_manager
        self.done, self.total = 0, max(total, 1)
        self.wm.progress_begin(0, self.total)

    def surface(self, skins):
        key = (self.rest, *(o.name for o in skins))
        if key not in self.surfaces:
            self.surfaces[key] = (_RestSkin if self.rest else PEN.SkinSurface)(self.context, skins)
        return self.surfaces[key]

    def signed(self, skins, points) -> tuple[np.ndarray, np.ndarray]:
        """(signed mm, ambiguous) of world points; NaN where a point is outside the skin's bounding box by more than
        a centimetre (it can't be under the skin there)."""
        s = self.surface(skins)
        p = np.asarray(points, np.float64).reshape(-1, 3)
        signed = np.full(len(p), np.nan)
        ambiguous = np.zeros(len(p), bool)
        margin = 10.0 / s.mm
        inside = np.all((p >= s.points.min(0) - margin) & (p <= s.points.max(0) + margin), axis=1)
        idx = np.flatnonzero(inside)
        tree = s.tree
        for lo in range(0, len(idx), _CHUNK):
            part = idx[lo:lo + _CHUNK]
            nearest, tri = np.zeros((len(part), 3)), np.zeros(len(part), np.int64)
            for k, i in enumerate(part):
                loc, _n, t, _d = tree.find_nearest(Vector(p[i]))
                nearest[k], tri[k] = loc, t
            signed[part], ambiguous[part] = s.skin.classify(p[part], nearest, tri, s.mm)
            self.step(len(part))
        self.step(len(p) - len(idx))
        return signed, ambiguous

    def distance(self, skins, points) -> np.ndarray:
        """Unsigned distance in mm of world points (every one, however far) to the skin."""
        s = self.surface(skins)
        tree = s.tree
        out = np.zeros(len(points))
        for i, p in enumerate(np.asarray(points, np.float64).reshape(-1, 3)):
            loc, _n, _t, d = tree.find_nearest(Vector(p))
            out[i] = d * s.mm if loc is not None else np.inf
            if i and not i % _CHUNK:
                self.step(_CHUNK)
        self.step(len(points) % _CHUNK)
        return out

    def step(self, n: int) -> None:
        self.done += n
        self.wm.progress_update(min(self.done, self.total))

    def end(self) -> None:
        self.wm.progress_end()


# --------------------------------------------------------------------------- the check


class Refused(Exception):
    """Nothing was checked; the message says why and what to do."""


def run(context, entries, opts, limits: G.Limits) -> list[G.Line]:
    """One line per check, for the export of `entries` (export.GroomEntry) with options `opts` (export.ExportOptions).
    Every strand counts, whatever share the viewport shows, and hair that moves with the skin is measured at rest
    against the skin at rest, as it is exported. Raises Refused for hair the export refuses to read: the view layer
    doesn't evaluate it, so it would be measured without its modifiers."""
    why = gexport.not_evaluated(context, entries)
    if why:
        raise Refused(why)
    moving = {e.obj.name for e in entries if gexport.follows_skin([e.obj])}
    with gexport.as_made([e.obj for e in entries]):
        return _run(context, entries, opts, limits, moving)


def _run(context, entries, opts, limits: G.Limits, moving=frozenset()) -> list[G.Line]:
    depsgraph = context.evaluated_depsgraph_get()
    mm = PEN.mm_per_unit(context)
    hairs, shapes, empty, no_radius, zero, uv, extent, read_ok = [], {}, [], [], {}, {}, {}, []
    counts: dict[str, int] = {}
    for e in entries:
        if e.obj is None or e.obj.type != "CURVES":
            empty.append(getattr(e.obj, "name", "?"))
            continue
        h = read(e.obj, depsgraph)
        if not len(h.sizes):
            empty.append(e.obj.name)
            continue
        read_ok.append((e, h))
        counts[e.obj.name] = len(h.sizes)
        over = np.flatnonzero(h.sizes > limits.max_points)
        hairs.append(G.Hair(e.obj.name, e.group_id, e.group_name, e.guides, int(len(h.sizes)), int(h.sizes.sum()),
                            int(h.sizes.max()), over))
        shapes[e.obj.name] = G.shape(h.sizes, h.positions, mm)
        if h.radius is None:
            no_radius.append(e.obj.name)
        else:
            bad = np.zeros(len(h.sizes), bool)
            np.logical_or.at(bad, G.strand_of_point(h.sizes), h.radius <= 0)
            zero[e.obj.name] = np.flatnonzero(bad)
        uv[e.obj.name] = h.uv
        finite = h.positions[np.isfinite(h.positions).all(1)]
        extent[e.obj.name] = float(np.linalg.norm(finite.max(0) - finite.min(0))) * mm if len(finite) else 0.0

    measured = []
    total = sum(len(h.sizes) + len(h.positions) for _, h in read_ok)
    m = _Measure(context, total) if read_ok else None
    try:
        for e, h in read_ok:
            name = e.obj.name
            m.rest = name in moving
            short = G.is_short(G.lengths(h.sizes, h.positions) * mm, limits.short_mm)
            root_skin, depth_skin, why = skins_for(context, e.obj)
            item = G.Measured(name, short=short, why=why)
            try:
                if root_skin:
                    item.skin = _label(root_skin)
                    item.distance_mm = m.distance(root_skin, h.positions[G.starts(h.sizes)])
                else:
                    m.step(len(h.sizes))
                if depth_skin:
                    item.depth_skin = _label(depth_skin)
                    signed, ambiguous = m.signed(depth_skin, h.positions)
                    item.under, item.depth_mm = G.under_strands(signed, ambiguous, h.sizes, limits.under(short))
                else:
                    m.step(len(h.positions))
            except PEN.Refused as exc:          # a skin that shows no faces
                item.why = str(exc)
            except Exception as exc:            # one skin that can't be read leaves the other hair measured
                item.why = f"{type(exc).__name__}: {exc}"
            measured.append(item)
    finally:
        if m is not None:
            m.end()

    checks = (("GROUPS", lambda: G.groups(hairs, opts.strand_ids)),
              ("COUNTS", lambda: G.counts(hairs, limits)),
              ("SHAPE", lambda: G.strand_shape(shapes, empty)),
              ("ROOTS", lambda: G.roots(measured, limits)),
              ("UNDER", lambda: G.under_skin(measured, limits)),
              ("WIDTH", lambda: G.width(no_radius, zero, opts.default_radius * 2000.0)),
              ("ROOT_UV", lambda: G.root_uvs(uv, opts.root_uv)),
              ("SIZE", lambda: G.size(extent, opts.scale, mm / 10.0, limits)))
    lines = []
    for cid, run_check in checks:
        try:
            lines.append(run_check())
        except Exception as exc:            # one check that can't run leaves the others
            lines.append(G.not_checked(cid, f"{type(exc).__name__}: {exc}"))
    for ln in lines:                         # Select can show the strands only where they are the hair's own
        ln.strands = {k: (np.asarray(v, np.int64), counts.get(k, 0)) for k, v in ln.strands.items()}
    return lines


def store(context, lines, at_export: bool) -> None:
    """Keep the result for the panel until the next check; the strands for Select, for this session."""
    st = context.scene.mfb_groom_check
    _STRANDS.pop(st.token, None)
    st.lines.clear()
    for ln in lines:
        item = st.lines.add()
        item.check, item.level, item.text = ln.check, ln.level, ln.text
        for n in ln.objects:
            item.objects.add().name = n
    st.token = uuid.uuid4().hex
    st.at_export = at_export
    _STRANDS[st.token] = [ln.strands for ln in lines]


def check(context, entries=None, opts=None) -> list[G.Line]:
    """The panel's Check: the ticked hair, with the panel's export settings."""
    from . import ui
    s = context.scene.mfb_groom
    if not s.items:
        ui.refresh(context)
    entries = ui.entries_from_settings(s) if entries is None else entries
    opts = ui.options_from_settings(s) if opts is None else opts
    lines = run(context, entries, opts, limits_of(context.scene.mfb_groom_check))
    store(context, lines, False)
    return lines


def at_export(context, entries, opts) -> str:
    """Export Groom's own check: kept for the panel; what to report, "" when all is fine. Never stops the export."""
    try:
        lines = run(context, entries, opts, limits_of(context.scene.mfb_groom_check))
        store(context, lines, True)
    except Refused:                         # hair the export refuses too: it says so itself, in the same words
        return ""
    except Exception as exc:
        return f"Groom Check couldn't run ({type(exc).__name__}: {exc})"
    found = U.summary(lines)
    return f"Groom Check: {found}. The Groom Exporter lists them" if found else ""


# --------------------------------------------------------------------------- properties and operators


class MFB_GroomCheckObject(bpy.types.PropertyGroup):
    pass                                    # its name: an object a line is about


class MFB_GroomCheckLine(bpy.types.PropertyGroup):
    check: StringProperty()
    level: StringProperty()
    text: StringProperty()
    objects: CollectionProperty(type=MFB_GroomCheckObject)


class MFB_GroomCheck(bpy.types.PropertyGroup):
    show_limits: BoolProperty(name="Limits", default=False, description="Show the limits Groom Check uses")
    root_mm: FloatProperty(
        name="Root Distance (mm)", default=G.EPIC_ROOT_MM, min=0.0, soft_max=50.0, precision=2,
        description="Roots farther than this from the skin are listed. 4 mm is what Epic's MetaHuman groom "
                    "verification allows")
    short_root_mm: FloatProperty(
        name="Short Hair Root (mm)", default=1.0, min=0.0, soft_max=50.0, precision=2,
        description="Root distance for short hair (peach fuzz, stubble), which sits close to the skin")
    under_mm: FloatProperty(
        name="Under the Skin (mm)", default=0.5, min=0.0, soft_max=50.0, precision=2,
        description="Strands with a point deeper than this under the skin are listed")
    short_under_mm: FloatProperty(
        name="Short Hair Under (mm)", default=0.2, min=0.0, soft_max=50.0, precision=2,
        description="How deep short hair (peach fuzz, stubble) may go under the skin")
    short_mm: FloatProperty(
        name="Short Hair Below (mm)", default=5.0, min=0.0, soft_max=100.0, precision=1,
        description="Hair whose strands are mostly shorter than this gets the short hair limits")
    max_points: IntProperty(
        name="Points per Strand", default=G.UE_POINTS_PER_STRAND, min=2,
        description="Strands with more points than this are listed. Unreal keeps 255 points of a strand and cuts "
                    "the rest")
    lines: CollectionProperty(type=MFB_GroomCheckLine)
    at_export: BoolProperty()               # the lines are from the last export
    token: StringProperty()                 # names the strands Select selects, kept for this session


def _line(context, index):
    st = context.scene.mfb_groom_check
    return st.lines[index] if 0 <= index < len(st.lines) else None


class MFB_OT_groom_check(bpy.types.Operator):
    """Find what will go wrong with the ticked hair in Unreal before you export it: roots off the skin, strands under
    it, guides alone in a group, too many points, no width, no root UVs, a wrong size"""
    bl_idname = "mfb.groom_check"
    bl_label = "Check"
    bl_options = {"REGISTER"}

    def execute(self, context):
        from . import ui
        s = context.scene.mfb_groom
        if not s.items:
            ui.refresh(context)
        gone = ui.drop_gone(s)                  # hair deleted since Refresh: not exported, so not checked
        try:
            found = U.summary(check(context))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Groom Check couldn't run ({type(exc).__name__}: {exc})")
            return {"CANCELLED"}
        self.report({"WARNING"} if found or gone else {"INFO"},
                    f"Groom Check: {found or 'no problems found'}" + (f". {ui.gone_note(gone)}" if gone else ""))
        return {"FINISHED"}


def _set_selection(obj, strands) -> None:
    """Select these strands of a hair object (its '.selection' on the curve domain), and no others."""
    cd = obj.data
    cd.selection_domain = "CURVE"
    a = cd.attributes.get(".selection")
    if a is not None and (a.domain != "CURVE" or a.data_type != "BOOLEAN"):
        cd.attributes.remove(a)
        a = None
    if a is None:
        a = cd.attributes.new(".selection", "BOOLEAN", "CURVE")
    mask = np.zeros(len(cd.curves), bool)
    mask[strands[strands < len(mask)]] = True
    a.data.foreach_set("value", mask)
    cd.update_tag()


class MFB_OT_groom_check_select(bpy.types.Operator):
    """Select what this line is about: the hair objects, and in Curves Sculpt Mode the strands it found"""
    bl_idname = "mfb.groom_check_select"
    bl_label = "Select"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        from ..blender.ctx import set_mode
        line = _line(context, self.index)
        if line is None:
            return {"CANCELLED"}
        layer = context.view_layer
        objs = [o for o in (bpy.data.objects.get(i.name) for i in line.objects) if o is not None]
        shown = [o for o in objs if o.name in layer.objects and o.visible_get(view_layer=layer) and not o.hide_select
                 and o.library is None]
        hidden = sorted({i.name for i in line.objects} - {o.name for o in shown})
        if not shown:
            self.report({"WARNING"}, f"Nothing to select: hidden or gone ({U.names(hidden)})")
            return {"CANCELLED"}
        kept = _STRANDS.get(context.scene.mfb_groom_check.token)
        found = kept[self.index] if kept is not None and self.index < len(kept) else {}
        # the strands, where the hair still has the strands it was checked with (a modifier that makes strands, or
        # an edit since, leaves the object selected alone)
        strands = {o: found[o.name][0] for o in shown if o.type == "CURVES" and o.name in found
                   and found[o.name][1] == len(o.data.curves) and o.data.library is None}
        if context.mode != "OBJECT" and layer.objects.active is not None:
            set_mode(layer.objects.active, "OBJECT")
        for o in layer.objects:
            if o.select_get(view_layer=layer):
                o.select_set(False, view_layer=layer)
        for o in shown:
            o.select_set(True, view_layer=layer)
        first = next(iter(strands), shown[0])
        layer.objects.active = first
        for o, idx in strands.items():
            _set_selection(o, idx)
        if strands:
            set_mode(first, "SCULPT_CURVES")
        count = sum(len(v) for v in strands.values())
        what = f"{count:,} {'strand' if count == 1 else 'strands'} of {U.names([o.name for o in strands])}" \
            if strands else U.names([o.name for o in shown])
        notes = []
        if strands and len(strands) > 1:
            notes.append(f"Curves Sculpt Mode shows {first.name}")
        missing = [o.name for o in shown if o.name in found and o not in strands]
        if missing:
            notes.append(f"strands not shown, as they changed since the check or a modifier makes them: "
                         f"{U.names(missing)}" if kept is not None else "check again to select the strands")
        elif kept is None and line.objects:
            notes.append("check again to select the strands")
        if hidden:
            notes.append(f"hidden or gone: {U.names(hidden)}")
        self.report({"INFO"}, f"Selected {what}" + "".join(f"; {n}" for n in notes))
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel


_ICONS = {U.ERROR: "CANCEL", U.WARNING: "ERROR", U.OK: "CHECKMARK"}


def _chars(context) -> int:
    width = context.region.width if context.region is not None else 300
    scale = context.preferences.system.ui_scale or 1.0
    return max(24, int(width / (7 * scale)))


def draw(layout, context) -> None:
    """Check, its limits, and the last result."""
    st = context.scene.mfb_groom_check
    row = layout.row(align=True)
    row.operator("mfb.groom_check", icon="VIEWZOOM")
    row.prop(st, "show_limits", text="", icon="PREFERENCES")
    if st.show_limits:
        col = layout.box().column(align=True)
        col.prop(st, "root_mm")
        col.prop(st, "under_mm")
        col.separator()
        col.prop(st, "short_mm")
        col.prop(st, "short_root_mm")
        col.prop(st, "short_under_mm")
        col.separator()
        col.prop(st, "max_points")
    if not st.lines:
        return
    box = layout.box()
    found = U.summary([G.Line(ln.check, ln.level, ln.text) for ln in st.lines if ln.check in G.TITLES])
    box.label(text=f"{'At export' if st.at_export else 'Checked'}: "
                   f"{found.split(' (')[0] if found else 'ready for Unreal'}")
    width = _chars(context)
    for i, ln in enumerate(st.lines):
        col = box.column(align=True)
        row = col.row(align=True)
        row.alert = ln.level == U.ERROR
        title = G.TITLES.get(ln.check, ln.check)
        if ln.level == U.OK:
            for k, part in enumerate(textwrap.wrap(f"{title}: {ln.text}", width)):
                col.label(text=part, icon=_ICONS[U.OK] if k == 0 else "BLANK1")
            continue
        row.label(text=title, icon=_ICONS.get(ln.level, "INFO"))
        if len(ln.objects):
            row.operator("mfb.groom_check_select", text="Select").index = i
        for part in textwrap.wrap(ln.text, width):
            col.label(text=part)


CLASSES = (MFB_GroomCheckObject, MFB_GroomCheckLine, MFB_GroomCheck, MFB_OT_groom_check, MFB_OT_groom_check_select)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_groom_check = PointerProperty(type=MFB_GroomCheck)


def unregister():
    del bpy.types.Scene.mfb_groom_check
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _STRANDS.clear()

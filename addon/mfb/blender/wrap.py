"""Neutral From Mesh with Any Topology (Expression Editor, Neutral Pose tab): wrap the head onto a head of any topology.

Place Landmarks asks for the points of core.wrap.LANDMARKS on the source mesh, one click each. They are stored on
the source object (`mfb_wrap_landmarks`: {key: point in the object's own space}), so they move with it, are saved
with the file, and serve again. A script sets them with set_landmarks, without a viewport, and Landmarks From Empties
takes them from empties named after their keys. neutral_from_mesh then wraps the head onto the source's surface
(core.wrap.wrap) and applies the result like any other neutral: lower LODs, joints, neck seam; the eyes, teeth and
lashes go with it. It ends with a Fit Report against the source and with how well the eyes and the mouth still close.
Another wrap takes the place of the last one: it starts from the DNA file that one started from (`mfb_wrap_from`),
never written again.
"""
from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

from ..core import wrap as W
from ..dna.reader import read_dna
from . import expression_ui as XU
from . import fit_report as FR
from . import pose_ui

PROP_LANDMARKS = "mfb_wrap_landmarks"
# armature: {"dna": the DNA file its last wrap started from, "was": what it held (_held), "made": the neutral the wrap
# made of it (_neutral), "lods", "joints": whether the wrap took the lower LODs and the joints along}
PROP_FROM = "mfb_wrap_from"
LABEL = {m.key: m.label for m in W.LANDMARKS}


def landmarks(obj) -> dict[str, np.ndarray]:
    """The landmarks placed on a source mesh, in its own space."""
    stored = obj.get(PROP_LANDMARKS)
    return {k: np.array(stored[k], np.float64) for k in W.KEYS if k in stored} if stored is not None else {}


SPACES = ("LOCAL", "WORLD")


def set_landmarks(obj, points: dict, space: str = "LOCAL") -> list[str]:
    """Set the landmarks of a source mesh from a script, without a viewport: `points` is a mapping {key: (x, y, z)},
    with the keys of core.wrap.KEYS, and takes the place of every landmark placed before; {} removes them all. `space`
    is what the points are in: "LOCAL", the object's own space, in which they are stored, or "WORLD", read through
    the object's matrix_world as it is now (after moving the object in the same script, call
    bpy.context.view_layer.update() first). Neutral From Mesh puts each on the nearest point of the mesh's surface.

    Returns the needed keys still missing, in the order Place Landmarks asks for them: [] once they are all there.
    Neutral From Mesh then checks where they are, and can still refuse them. Raises TypeError for an object that
    isn't a mesh or points that aren't a mapping, and ValueError for a key that isn't a landmark's, a point that
    isn't three finite numbers, another space, or in "WORLD" an object whose matrix_world can't be inverted (scaled
    to nothing); nothing is changed then."""
    if not isinstance(obj, bpy.types.Object) or obj.type != "MESH":
        raise TypeError(f"{getattr(obj, 'name', obj)!r} is not a mesh object")
    if not hasattr(points, "keys"):         # a list or an iterator would read as no landmark and remove them all
        raise TypeError(f"points is a {type(points).__name__}: give a dict of {{key: (x, y, z)}}")
    points = {k: points[k] for k in points.keys()}          # a dict, or the property of another source
    if space not in SPACES:
        raise ValueError(f"space {space!r}: give 'LOCAL' or 'WORLD'")
    unknown = [k for k in points if k not in W.KEYS]
    if unknown:
        raise ValueError("Not the key of a landmark: " + ", ".join(map(_unknown, unknown)))
    placed = {}
    for k in (k for k in W.KEYS if k in points):
        try:
            p = np.array(points[k], np.float64)
        except (TypeError, ValueError):
            p = None
        if p is None or p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError(f"{k}: {points[k]!r} is not three finite numbers")
        placed[k] = p
    if space == "WORLD" and placed:
        placed = dict(zip(placed, _to_local(obj, list(placed.values()))))
    _store(obj, placed)
    return W.missing(placed)


def _to_local(obj, world) -> np.ndarray:
    """World-space points in the object's own space; ValueError when its matrix_world can't be inverted."""
    try:
        local = XU._local(obj, np.array(world, np.float64).reshape(-1, 3))
    except np.linalg.LinAlgError:
        local = None
    if local is None or not np.isfinite(local).all():
        raise ValueError(f"{obj.name} is scaled to nothing: its matrix_world can't be inverted")
    return local


def _near(key) -> str | None:
    """The landmark's key closest to `key`, which isn't one, or None."""
    near = difflib.get_close_matches(str(key).lower(), W.KEYS, n=1)
    return near[0] if near else None


def _unknown(key, shown=None) -> str:
    """`key`, which isn't a landmark's, quoted (or `shown` in its place), with the key it is closest to."""
    near = _near(key)
    return repr(key if shown is None else shown) + (f" (did you mean {near!r}?)" if near else "")


def _store(obj, placed: dict) -> None:
    if placed:
        obj[PROP_LANDMARKS] = {k: [float(c) for c in p] for k, p in placed.items()}
    else:
        obj.pop(PROP_LANDMARKS, None)


def counts(obj) -> tuple[int, int]:
    """(landmarks placed among those needed, placed among the optional ones), for the panel."""
    stored = obj.get(PROP_LANDMARKS)
    keys = set(stored.keys()) if stored is not None else set()
    return len(keys & set(W.NEEDED)), len(keys & set(W.KEYS) - set(W.NEEDED))


def to_place(placed: dict) -> str:
    """What is left to place before a wrap takes the landmarks `placed`, for the panel and the status line, or ""."""
    left = W.missing(placed)
    if left and left[0] in W.LOWER_LIP:
        return f"Open mouth: place its {len(left)} other landmark{'s' if len(left) > 1 else ''}, or none of the 3"
    return f"{len(left)} landmarks still needed" if left else ""


def _world_points(obj, placed: dict) -> dict[str, np.ndarray]:
    return {k: XU._world(obj, p[None])[0] for k, p in placed.items()}


class _Setup:
    """The head, its DNA mesh and the source a wrap works with; raises XU._Refused when one can't be used."""

    def __init__(self, context):
        self.options, self.arm = XU._st(context), XU._arm(context)
        self.source = self.options.source_mesh
        self.head, self.mesh = FR._head_and_mesh(self.arm)
        if self.head is None:
            raise XU._Refused(self.mesh)
        if self.source is None or self.source.type != "MESH":
            raise XU._Refused("Pick a mesh object")
        own = {o.data for o in self.arm.children if o.type == "MESH" and "mfb_mesh_index" in o} | {self.head.data}
        if self.source.data in own or XU.G.PROP_BUILT in self.source:       # the wrap changes or removes these
            raise XU._Refused(f"{self.source.name} is one of {self.arm.name}'s own meshes, or shares its data with "
                              f"one: pick another mesh")
        why = FR.not_shown(context, self.head) or FR.not_shown(context, self.source)
        if why:
            raise XU._Refused(why)
        try:
            self.parts = W.Head(self.mesh)
        except W.NotAHead as exc:
            raise XU._Refused(f"{self.head.name} doesn't have the MetaHuman head's LOD 0 topology ({exc}): its "
                              f"landmarks can't be found") from None
        self.tree = FR.reference_tree(context, self.source)
        if self.tree is None:
            raise XU._Refused(f"{self.source.name} has no faces")
        self.space = XU._space(self.arm, XU._dna(self.arm))
        # the head as its DNA has it, in world space
        self.points = XU._world(self.head, XU._to_blender(self.space, self.mesh.positions))

    def surface(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The source's nearest point to each world-space point, and its normal there."""
        hits = [self.tree.find_nearest(Vector(p)) for p in points]
        return np.array([h[0] for h in hits]).reshape(-1, 3), np.array([h[1] for h in hits]).reshape(-1, 3)


def _digest(values) -> str:
    """Of arrays, whatever the types they are held in between a file and the working DNA."""
    found = hashlib.sha1()
    for v in map(np.asarray, values):
        found.update(v.astype(np.float32 if v.dtype.kind == "f" else np.int64).tobytes())
    return found.hexdigest()


def _neutral(dna, mesh_index: int) -> str:
    """A digest of the neutral: the LOD 0 head's points and the joints at rest."""
    d = dna.definition
    return _digest((dna.meshes[mesh_index].positions, d.neutral_translations, d.neutral_rotations))


def _held(dna) -> str:
    """A digest of all that a wrap takes from the DNA it starts from: the joints, and every mesh's points, normals
    and skin."""
    d = dna.definition
    values = [d.neutral_translations, d.neutral_rotations, d.joint_parents]
    for m in (m for m in dna.meshes if m is not None):
        values += [m.positions, m.normals, m.layout_normals]
        values += [np.concatenate(skin) for skin in (m.skin_weights, m.skin_joints) if len(skin)]
    return _digest(values)


def _start(op, s: _Setup):
    """What a wrap starts from: (the DNA from before the character's last wrap, its head in world space, whether that
    wrap left out something the options now ask for). The new wrap takes that one's place: a wrap keeps the small
    shapes of what it starts from, so over the last one it would keep its folds and stretches. (None, the head as it
    is, False) when there is none to replace: no wrap yet, or the neutral was changed otherwise since, unless faces the
    wrap turned over are still so."""
    last, mi = s.arm.get(PROP_FROM), int(s.head["mfb_mesh_index"])
    if not hasattr(last, "to_dict"):
        return None, s.points, False
    last, st = last.to_dict(), s.options
    try:
        dna = read_dna(last["dna"], blend_shapes=False)
    except (OSError, ValueError):                           # ValueError: not a DNA file, or a damaged one
        dna = None
    if dna is None or _held(dna) != last["was"]:
        op.report({"WARNING"}, f"{Path(last['dna']).name}, the DNA from before the last wrap, is gone or has changed: "
                               f"this wrap starts from the head as it is")
        return None, s.points, False
    before = XU._world(s.head, XU._to_blender(s.space, dna.meshes[mi].positions))
    if last["made"] != _neutral(XU._dna(s.arm), mi) and not W.folds(s.parts, before, s.points).any():
        return None, s.points, False
    before[s.parts.seam] = s.points[s.parts.seam]
    return dna, before, (st.transfer_lods and not last["lods"]) or (st.match_joints and not last["joints"])


def neutral_from_mesh(op, context):
    """Wrap the head onto the picked mesh and apply it as the neutral (MFB_OT_expr_neutral_from_mesh)."""
    try:
        return _wrap_and_apply(op, context)
    except XU._Refused as exc:
        op.report({"ERROR"}, str(exc))
        return {"CANCELLED"}


def _wrap_and_apply(op, context):
    s = _Setup(context)
    placed = _world_points(s.source, landmarks(s.source))
    region = None
    if XU._st(context).wrap_face_only:
        region, what = FR._region(s.head, s.mesh)
        if not region.any():
            raise XU._Refused(f"The {what} holds no vertex")
    last, start, pending = _start(op, s)
    why = W.misplaced(s.parts, start, placed)
    if why:
        raise XU._Refused(f"{s.source.name}: {why}")
    keys = list(placed)
    on, _ = s.surface([placed[k] for k in keys])
    off = np.linalg.norm(on - [placed[k] for k in keys], axis=1)
    if off.max() > 0.02 * s.parts.size(start):
        raise XU._Refused(f"{s.source.name} has changed under its landmarks, or one is off its surface: place this "
                          f"one again: {LABEL[keys[int(off.argmax())]]}")
    if s.options.transfer_lods:                             # _apply_neutral asks again, once the head has changed
        XU._lod_meshes(s.arm, XU._dna(s.arm), int(s.head["mfb_mesh_index"]))
    XU._end_game_preview(op, s.arm)
    wm = context.window_manager
    wm.progress_begin(0.0, 1.0)
    try:
        target = W.wrap(s.parts, start, dict(zip(keys, on)), s.surface, region, wm.progress_update)
    finally:
        wm.progress_end()
    over, near = W.turned(s.parts, start, target, dict(zip(keys, on)))
    folds = f"{over} face{'s' if over > 1 else ''} turned over, most near: {LABEL[near]}" if over else ""
    geometry, mi = XU._Geometry([s.head]), int(s.head["mfb_mesh_index"])
    if last is None:
        record = {"dna": s.arm["mfb_head_dna"], "was": _held(XU._dna(s.arm))}
    else:
        record = {k: s.arm[PROP_FROM][k] for k in ("dna", "was")}
    st, saved, bare = s.options, pose_ui.commits, set()
    try:
        XU._set_basis(s.head, XU._local(s.head, target))
    except BaseException:
        geometry.restore()
        raise
    try:                                                    # a new working copy, so undo gives back the DNA too
        done = XU._apply_neutral(op, context, geometry, bare, start=last, pending=pending,
                                 follow=lambda dna, old, new, fixed, nearest: W.followers(
                                     dna, mi, s.parts, old, new, fixed, nearest, XU._rigid(s.arm, dna, mi)))
    finally:
        if pose_ui.commits != saved:                        # saved, even when something failed after that
            s.arm[PROP_FROM] = {**record, "made": _neutral(XU._dna(s.arm), mi), "lods": st.transfer_lods,
                                "joints": st.match_joints}
    if folds:
        op.report({"WARNING"}, f"{folds}. Check the landmarks there, then click Neutral From Mesh again")
    if done != {"FINISHED"}:
        geometry.restore()                                  # the DNA has this neutral already
        if folds:
            st.status = f"The neutral face has not changed. {folds}"
        return done
    XU._warn_unchecked(op, bare)
    try:
        fit = FR.measure(context, s.arm, s.source, s.tree)
    except XU._Refused as exc:                              # the neutral is applied all the same
        fit = f"No Fit Report: {exc}"
    dna = XU._dna(s.arm)
    note, warning = closing_note(W.closing(dna, mi, s.parts), XU._cm_per_unit(dna) * 10.0,
                                 XU._target_head(s.arm, joints=False)[0] is not None)
    if warning:
        op.report({"WARNING"}, warning)
    st.status = ". ".join(filter(None, (fit, folds, note)))
    op.report({"INFO"}, st.status)
    return done


def closing_note(gaps: dict, mm: float, shapes: bool) -> tuple[str, str]:
    """(status, warning or "") for what core.wrap.closing found, `mm` millimetres per DNA unit. `shapes`: whether the
    assembled head has the DNA's blend shapes; without them the face shown closes less than the DNA does."""
    wide = [f"{k} {gap * mm:.1f} mm" for k, (gap, share) in gaps.items() if share > W.WIDE[k]]
    closed = [k for k in gaps if gaps[k][1] <= W.WIDE[k]]
    missed = [k for k in W.CHECKED if k not in gaps]
    note = []
    if wide:
        note.append(f"Gaps left when closed: {', '.join(wide)}")
    elif closed:
        note.append("The eyes and mouth close" if not missed else f"Closes: {', '.join(closed)}")
    if missed:
        note.append(f"Closing not checked, the DNA lacks its controls: {', '.join(missed)}")
    if gaps and not shapes:
        note.append("Checked on the DNA: this head was assembled without its blend shapes")
    warning = [f"The eyes or the mouth no longer close fully: {', '.join(wide)} left open. Check their landmarks, or "
               f"sculpt the closing expression"] if wide else []
    if missed:
        warning.append(f"Whether these close wasn't checked, the DNA lacks their controls: {', '.join(missed)}")
    return ". ".join(note), ". ".join(warning)


# --------------------------------------------------------------------------- placing the landmarks


NAVIGATION = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE", "TRACKPADPAN",
              "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION", "ACCENT_GRAVE",
              *(f"NUMPAD_{k}" for k in (*range(10), "PERIOD", "PLUS", "MINUS"))}
KEYS_TEXT = "Click: place   Left / Right: previous / next   Delete: remove   Enter or Esc: finish"
PLACED, CURRENT = (0.25, 0.8, 1.0, 1.0), (1.0, 0.65, 0.1, 1.0)


NO_VIEWPORT = ("Place Landmarks takes clicks in a 3D Viewport. From a script, call wrap.set_landmarks, or select "
               "empties named after the landmarks and run Landmarks From Empties (mfb.expr_wrap_from_empties)")


class MFB_OT_wrap_landmarks(bpy.types.Operator):
    """Place the landmarks that guide Neutral From Mesh on the picked mesh, one click each. A circle shows about
    where the next one goes. Enter or Esc finishes and keeps them; start again to add or correct some"""
    bl_idname = "mfb.expr_wrap_landmarks"
    bl_label = "Place Landmarks"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None and XU._st(context).source_mesh is not None

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":      # a script's INVOKE_DEFAULT, say
            self.report({"ERROR"}, NO_VIEWPORT)
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            self.report({"ERROR"}, "Switch to Object Mode first")
            return {"CANCELLED"}
        try:
            self.setup = _Setup(context)
        except XU._Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.source = self.setup.source
        if not self.source.visible_get():
            self.report({"ERROR"}, f"{self.source.name} is hidden: show it first")
            return {"CANCELLED"}
        self.placed = landmarks(self.source)
        self.at = W.KEYS.index((W.missing(self.placed) or W.KEYS)[0])
        self.area, self.space = context.area, context.space_data
        self.isolated = _isolate(context, self.source)
        self.guess = self._guess()
        self.handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (self,), "WINDOW", "POST_PIXEL")
        context.workspace.status_text_set(f"Landmarks on {self.source.name}:   {KEYS_TEXT}")
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def execute(self, context):     # called with no mouse event: from a script, or in background mode (blender -b)
        self.report({"ERROR"}, NO_VIEWPORT)
        return {"CANCELLED"}

    def modal(self, context, event):
        try:
            return self._event(context, event)
        except ReferenceError:                              # the source or the viewport is gone
            self._close(context)
            return {"CANCELLED"}
        except BaseException:
            self._close(context)
            raise

    def cancel(self, context):                              # Blender ends it: another file, quitting
        self._close(context)

    def _event(self, context, event):
        region = _region_under(self.area, event)
        if event.type in NAVIGATION or event.type in {"MOUSEMOVE", "TIMER", "WINDOW_DEACTIVATE"}:
            self.area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.alt:         # Emulate 3 Button Mouse turns the view
            return {"PASS_THROUGH"}
        if event.value not in {"PRESS", "DOUBLE_CLICK"}:    # two landmarks clicked in a row can be a double click
            return {"RUNNING_MODAL"}
        if event.type in {"ESC", "RET"}:
            self._close(context)
            XU._st(context).status = (f"Landmarks on {self.source.name}: {len(self.placed)} placed. "
                                      f"{to_place(self.placed) or 'Ready to wrap'}")
            return {"FINISHED"}
        if event.type == "LEFTMOUSE" and region is not None:
            point = self._under(region, event)
            if point is not None:
                self.place(point)
        elif event.type in {"RIGHT_ARROW", "DOWN_ARROW", "TAB"}:
            self.at = (self.at + 1) % len(W.KEYS)
        elif event.type in {"LEFT_ARROW", "UP_ARROW"}:
            self.at = (self.at - 1) % len(W.KEYS)
        elif event.type in {"DEL", "BACK_SPACE", "X"}:
            self.placed.pop(W.KEYS[self.at], None)
            _store(self.source, self.placed)
        self.guess = self._guess()
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def place(self, point) -> None:
        """Put the current landmark at a world-space point and go to the next one not placed yet."""
        self.placed[W.KEYS[self.at]] = XU._local(self.source, np.array(point)[None])[0]
        _store(self.source, self.placed)
        n = len(W.KEYS)
        self.at = next((i % n for i in range(self.at + 1, self.at + n) if W.KEYS[i % n] not in self.placed), self.at)

    def _under(self, region, event):
        """The source's surface under the mouse, in world space, or None."""
        xy = (event.mouse_x - region.x, event.mouse_y - region.y)
        origin = view3d_utils.region_2d_to_origin_3d(region, region.data, xy)
        return self.setup.tree.ray_cast(origin, view3d_utils.region_2d_to_vector_3d(region, region.data, xy))[0]

    def _guess(self) -> np.ndarray:
        """About where the current landmark goes on the source: where the head has it, moved as the landmarks placed
        so far say."""
        shown, placed = self.setup.parts.shown(self.setup.points), _world_points(self.source, self.placed)
        at = shown[W.KEYS[self.at]]
        if placed:
            a, b = np.array([shown[k] for k in placed]), np.array(list(placed.values()))
            fit = W.similarity(a, b)[2] if len(placed) >= 5 else lambda p: p + (b - a).mean(0)
            near = int(np.linalg.norm(a - at, axis=1).argmin())
            at = fit(at) + b[near] - fit(a[near])
        return self.setup.surface([at])[0][0]

    def _close(self, context) -> None:
        if self.handle is None:
            return
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        self.handle = None
        context.workspace.status_text_set(None)
        try:
            if self.isolated and self.space.local_view:
                _local_view(context, self.area)
            self.area.tag_redraw()
        except ReferenceError:
            pass


def _region_under(area, event):
    """The 3D region of the viewport under the mouse (one of four in a quad view), or None over its other regions."""
    over = [r for r in area.regions if r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height]
    return over[0] if over and all(r.type == "WINDOW" for r in over) else None


def _local_view(context, area) -> None:
    window = next(r for r in area.regions if r.type == "WINDOW")
    with context.temp_override(area=area, region=window):
        bpy.ops.view3d.localview(frame_selected=False)


def _isolate(context, obj) -> bool:
    """Show the source alone, in Local View, so the character over it doesn't hide it. False when the viewport is in
    Local View already: the user chose what it shows."""
    if context.space_data.local_view:
        return False
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    for o in selected:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    _local_view(context, context.area)
    obj.select_set(obj in selected)
    for o in selected:
        o.select_set(True)
    context.view_layer.objects.active = active
    return True


def _draw(op) -> None:
    """The landmarks placed, the current one's circle and what to click, over the viewport."""
    import blf
    from gpu_extras.presets import draw_circle_2d
    context = bpy.context
    try:
        if context.area != op.area:
            return
        region, rv3d = context.region, context.region_data
        key = W.KEYS[op.at]

        def circle(point, colour, radius):
            xy = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(point))
            if xy is not None:
                draw_circle_2d(xy, colour, radius, segments=24)
        for k, p in _world_points(op.source, op.placed).items():
            for r in (2.0, 4.0):
                circle(p, CURRENT if k == key else PLACED, r)
        if key not in op.placed:
            circle(op.guess, CURRENT, 14.0)
        scale = context.preferences.system.ui_scale
        left = 20.0 * scale + next((r.width for r in op.area.regions if r.type == "TOOLS"), 0)
        need, extra = counts(op.source)
        lines = ((LABEL[key] + ("" if key in W.NEEDED else "  (optional)"), 20, CURRENT),
                 (f"{op.at + 1} of {len(W.KEYS)}, {'placed' if key in op.placed else 'click it on the mesh'}. Needed: "
                  f"{need} of {len(W.NEEDED)}, optional: {extra} of {len(W.KEYS) - len(W.NEEDED)}", 13, (1, 1, 1, 1)),
                 (KEYS_TEXT, 13, (1, 1, 1, 0.7)))
        y = 90.0 * scale
        for text, size, colour in lines:
            blf.size(0, size * scale)
            blf.color(0, *colour)
            blf.position(0, left, y, 0)
            blf.draw(0, text)
            y -= (size + 8) * scale
    except ReferenceError:
        return


_COPY = re.compile(r"\.\d{3,}$")       # what Blender adds to the name of a copy: nose_tip.001


class MFB_OT_wrap_from_empties(bpy.types.Operator):
    """Place landmarks on the picked mesh where the selected empties are, each empty named after its landmark's key
    (nose_tip, eye_in_l...; the .001 of a copy left out). The others stay, unless Replace is on, for this run"""
    bl_idname = "mfb.expr_wrap_from_empties"
    bl_label = "Landmarks From Empties"
    bl_options = {"REGISTER", "UNDO"}

    replace: bpy.props.BoolProperty(name="Replace", description="Remove the landmarks no selected empty is named after",
                                    default=False, options={"SKIP_SAVE"})     # never remembered for the next run

    @classmethod
    def poll(cls, context):
        return XU._st(context).source_mesh is not None

    def execute(self, context):
        source = XU._st(context).source_mesh
        context.view_layer.update()                 # empties a script has just made or moved, where they are now
        found, other, kind = {}, [], []             # left out, said: not named after a landmark, not an empty
        for obj in sorted(context.selected_objects, key=lambda o: o.name):
            key = _COPY.sub("", obj.name)
            if obj.type != "EMPTY":
                if key.lower() in W.KEYS:           # a marker of another kind (not the head, nor the rest)
                    kind.append(f"{obj.name!r} (a {obj.type.lower()})")
                continue
            if key not in W.KEYS:
                other.append((_near(key) is None, _unknown(key, obj.name)))
            elif key in found:
                self.report({"ERROR"}, f"{found[key].name} and {obj.name} are both for the landmark {key}: select "
                                       f"one of them")
                return {"CANCELLED"}
            else:
                found[key] = obj
        other = [said for _, said in sorted(other, key=lambda o: o[0])]     # those close to a key first
        left_out = "; ".join(([f"not named after a landmark: {_listed(other)}"] if other else [])
                             + ([f"not an empty: {_listed(kind)}"] if kind else []))
        if not found:
            why = f". {left_out[0].upper()}{left_out[1:]}" if left_out else ""
            self.report({"ERROR"}, "Select empties named after the landmarks they place, such as nose_tip or eye_in_l "
                                   "(the guide lists them)" + why)
            return {"CANCELLED"}
        keys = list(found)
        try:
            points = dict(zip(keys, _to_local(source, [found[k].matrix_world.translation for k in keys])))
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        set_landmarks(source, points if self.replace else {**landmarks(source), **points})
        placed = landmarks(source)
        said = (f"Landmarks on {source.name}: {len(found)} from empties, {len(placed)} placed. "
                f"{to_place(placed) or 'Ready to wrap'}")
        if left_out:
            said += f". Left out, {left_out}"
        XU._st(context).status = said
        self.report({"WARNING" if left_out else "INFO"}, said)
        return {"FINISHED"}


def _listed(said: list, most: int = 3) -> str:
    return ", ".join(said[:most]) + (f" and {len(said) - most} more" if len(said) > most else "")


class MFB_OT_wrap_clear(bpy.types.Operator):
    """Remove every landmark placed on the picked mesh"""
    bl_idname = "mfb.expr_wrap_clear"
    bl_label = "Clear Landmarks"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        source = XU._st(context).source_mesh
        return source is not None and PROP_LANDMARKS in source

    def execute(self, context):
        _store(XU._st(context).source_mesh, {})
        return {"FINISHED"}


CLASSES = (MFB_OT_wrap_landmarks, MFB_OT_wrap_from_empties, MFB_OT_wrap_clear)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

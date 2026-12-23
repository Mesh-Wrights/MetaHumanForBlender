"""Expression Contact Sheet: render chosen expressions into one labelled image, the original next to the edited one.

Each tile is a still render of the face in one expression, through a camera of the scene, captioned with the
expression's name by Blender's render stamp (its Note). The "edited" tiles show the head as the live rig shows it now.
The "original" tiles show it as the DNA the head was assembled from (or another DNA file) poses it: that DNA's RigLogic
drives the face (rig.run_from), and the head's shape keys hold that DNA's shapes while they render. The tiles are laid
out with numpy (core/contact_sheet.py), not the compositor, and the sheet is saved next to the .blend file.

The face's pose, the shape keys, the live rig and every render setting it changes are given back when it ends, stops
or fails: the sheet changes nothing in the scene.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty, PointerProperty, StringProperty

from . import expression_ui as XU
from . import meshio as MIO
from . import rig
from ..core import contact_sheet as CS
from ..dna.reader import read_dna

ENGINES = {"EEVEE": ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"),        # 4.2 to 4.5 call EEVEE BLENDER_EEVEE_NEXT
           "WORKBENCH": ("BLENDER_WORKBENCH",)}
SHAPES_TOL = 1e-6           # a shape key this close (relative to the head's size) to the original's is left as it is
_running = None             # the sheet being rendered, while the operator runs modal


class Refused(Exception):
    """The sheet can't be made: nothing was changed."""


def _props(context):
    return context.scene.mfb_contact_sheet


def engine_id(kind: str, render=None) -> str | None:
    """The render engine of this Blender for "EEVEE" or "WORKBENCH", or None if it has none. Tried on the render
    settings and put back: the engine menu's items don't list the built-in engines."""
    render = render or bpy.context.scene.render
    was = render.engine
    for e in ENGINES[kind]:
        try:
            render.engine = e
        except TypeError:
            continue
        render.engine = was
        return e
    return None


def _camera(context):
    p = _props(context)
    cam = p.camera if p.camera is not None and p.camera.type == "CAMERA" else context.scene.camera
    return cam if cam is not None and cam.type == "CAMERA" else None


def _shape_meshes(arm) -> list:
    """The meshes the face rig gives shape weights to that have shape keys."""
    return [o for o in rig.face_meshes(arm) if o.data.shape_keys is not None]


def _expressions(context, arm) -> list[tuple[str, dict]]:
    """(name, raw attribute values) of each expression or bookmark the sheet shows, in order. Raises Refused."""
    p, st = _props(context), XU._st(context)
    if p.source == "BOOKMARKS":
        if not st.bookmarks:
            raise Refused("No bookmarks: add some under Bookmarks, Animation and Files, or pick Changed or All")
        return [(b.name, json.loads(b.values)) for b in st.bookmarks]
    graph = XU._graph(arm)
    if p.source == "ALL":
        controls = [c for c, e in graph.items() if not e.is_psd]
    else:
        head = XU._head_mesh(arm)
        if head is None:
            raise Refused(f"{arm.name} has no LOD 0 head mesh to compare with its DNA: assemble it again")
        controls = XU._changed_expressions(arm, XU._dna(arm), int(head["mfb_mesh_index"]), graph)
        if controls is None:
            raise Refused(f"Can't read the DNA {arm.name} was assembled from, to see what changed: "
                          f"{XU._original_path(arm)}")
        if not controls:
            raise Refused("No expression differs from the DNA the head was assembled from: pick Bookmarks or All")
    controls = sorted(controls, key=lambda c: graph[c].name.lower())
    return [(graph[c].name, XU._expression_values(arm, graph, c)) for c in controls]


def _before_path(context, arm) -> str:
    p = _props(context)
    if p.before == "FILE":
        if not p.before_file:
            raise Refused("Pick the DNA file the original tiles show (Original DNA), or pick Assembled From")
        return bpy.path.abspath(p.before_file)
    return XU._original_path(arm)


def _read_before(path: str, arm):
    """The DNA the original tiles show, with the geometry of the meshes that have shape keys. Raises Refused."""
    meshes = _shape_meshes(arm)
    wanted = {int(o["mfb_mesh_index"]) for o in meshes if "mfb_mesh_index" in o}
    name = Path(path).name
    try:
        dna = read_dna(path, meshes=wanted)
    except Exception as exc:                # a missing file, not a DNA, a damaged one: all say why
        raise Refused(f"Can't read {name}, for the original tiles: {exc}") from exc
    if dna.definition is None or dna.behavior is None or not dna.definition.raw_control_names:
        raise Refused(f"{name} has no face rig: pick the DNA of {arm.name}'s head")
    for o in meshes:
        mi = o.get("mfb_mesh_index")
        if mi is None:
            continue
        m = dna.meshes[int(mi)] if dna.meshes is not None and int(mi) < len(dna.meshes) else None
        if m is None or len(m.positions) != len(o.data.vertices):
            have = "no such mesh" if m is None else f"{len(m.positions)} vertices"
            raise Refused(f"{name} isn't a DNA of {arm.name}'s head: for {o.name} it has {have}, the head "
                          f"{len(o.data.vertices)}")
    return dna


class _Sheet:
    """One contact sheet being rendered: a tile per step, then the sheets composed and written."""

    def __init__(self, context, op):
        self.op = op
        self.scene = context.scene
        self.arm = arm = XU._arm(context)
        p = _props(context)
        if arm.get(rig.PROP_EDITING) == "head":
            raise Refused("Finish editing the pose in the Pose Editor first")
        if rig.baked(arm):
            raise Refused(rig.baked_message(arm))
        if not bpy.data.filepath:
            raise Refused("Save the .blend file first: the contact sheet is saved next to it")
        self.camera = _camera(context)
        if self.camera is None:
            raise Refused("Pick a Camera that sees the face, or give the scene a camera")
        self.engine = engine_id(p.engine, context.scene.render)
        if self.engine is None:
            raise Refused(f"This Blender has no {p.engine.title()} render engine: pick the other one")
        self.items = _expressions(context, arm)
        self.pair = p.sides == "BOTH"
        self.before = _read_before(_before_path(context, arm), arm) if self.pair else None
        self.size, self.columns = int(p.tile_size), int(p.columns)
        folder = Path(bpy.path.abspath("//"))
        stem = Path(bpy.data.filepath).stem
        self.paths = CS.sheet_paths(folder, stem, len(CS.sheets(len(self.items))), lambda f: f.exists())
        # the edited tiles first, with the live rig as it is; then the original ones, with the other DNA's
        self.jobs = [(i, "edited", values, CS.label(name, "edited" if self.pair else ""))
                     for i, (name, values) in enumerate(self.items)]
        if self.pair:
            self.jobs += [(i, "original", values, CS.label(name, "original"))
                          for i, (name, values) in enumerate(self.items)]
        self.files: dict[tuple[int, str], Path] = {}
        self.done = 0
        self.missing = 0                    # shapes of the other DNA with no shape key on the head
        self._settings: list[tuple[object, str, object]] = []
        self._keys: list[tuple[object, str, np.ndarray]] = []
        self._original = False
        self._closed = False
        XU._end_game_preview(op, arm)       # the tiles show the face at its own LOD, with its own meshes
        self.pose = XU._pose_state(arm)
        self.tmp = None
        self._hold = ExitStack()
        self._hold.enter_context(rig.handlers_paused())     # rendering changes frame: no rig runs from its keys
        try:
            self.tmp = Path(tempfile.mkdtemp(prefix="mfb_contact_sheet_"))
            rig.forget(arm, "head")         # the edited tiles: the working copy as saved
            self._render_settings()
        except BaseException:
            try:
                self.close()
            finally:
                self.remove_tiles()
            raise

    # ------------------------------------------------------------------ settings

    def _set(self, owner, attr: str, value) -> None:
        if not hasattr(owner, attr):            # a setting this Blender doesn't have
            return
        old = getattr(owner, attr)
        if not isinstance(old, (bool, int, float, str)) and old is not None and not isinstance(old, bpy.types.ID):
            old = tuple(old)
        self._settings.append((owner, attr, old))
        setattr(owner, attr, value)

    def _render_settings(self) -> None:
        scene, r = self.scene, self.scene.render
        self._set(scene, "camera", self.camera)
        self._set(r, "engine", self.engine)
        for attr, value in (("resolution_x", self.size), ("resolution_y", self.size), ("resolution_percentage", 100),
                            ("pixel_aspect_x", 1.0), ("pixel_aspect_y", 1.0), ("use_border", False),
                            ("use_sequencer", False), ("use_multiview", False), ("use_stamp", True)):
            self._set(r, attr, value)
        for prop in r.bl_rna.properties:      # the Note only: every other stamp field off, whichever this Blender has
            if prop.identifier.startswith("use_stamp_") and prop.type == "BOOLEAN" and not prop.is_readonly:
                self._set(r, prop.identifier, prop.identifier == "use_stamp_note")
        self._set(r, "stamp_note_text", "")
        self._set(r, "stamp_font_size", max(12, self.size // 22))
        self._set(r, "stamp_foreground", (1.0, 1.0, 1.0, 1.0))
        self._set(r, "stamp_background", (0.0, 0.0, 0.0, 0.6))
        im = r.image_settings               # media_type (Blender 5): an image, not a video, before the file format
        wanted = [(a, v) for a, v in (("media_type", "IMAGE"), ("file_format", "PNG"), ("color_mode", "RGB"),
                                      ("color_depth", "8")) if hasattr(im, a)]
        self._settings += [(im, a, getattr(im, a)) for a, _v in wanted]     # all before any: each limits the next
        for a, v in wanted:
            setattr(im, a, v)
        self._set(r, "use_file_extension", True)
        self._set(r, "filepath", str(self.tmp / "tile"))

    # ------------------------------------------------------------------ the original DNA

    def _use_original(self) -> None:
        """Run the face from the other DNA, with its shapes in the head's shape keys."""
        arm, dna = self.arm, self.before
        names = dna.definition.blend_shape_channel_names
        lookup = {n: i for i, n in enumerate(names)}
        working = XU._dna(arm).definition.blend_shape_channel_names
        space = rig.character_space(arm, dna)
        maps = {}
        for obj in _shape_meshes(arm):
            blocks = obj.data.shape_keys.key_blocks
            recorded = dict(obj.get("mfb_shape_channels", {}))
            kmap = []
            for kb in blocks:
                c = recorded.get(kb.name)
                name = working[c] if c is not None and 0 <= c < len(working) else kb.name
                kmap.append(lookup.get(name, -1))
            kmap = np.array(kmap, np.intp)
            if len(kmap):
                kmap[0] = -1                    # the Basis
            maps[obj.name] = kmap
            mi = obj.get("mfb_mesh_index")
            if mi is None:
                continue                        # a mesh of the user's: its keys are its own, only their weights change
            m = dna.meshes[int(mi)]
            targets = {int(t.channel): t for t in m.blend_shapes}
            basis = MIO.basis_positions(obj.data)
            tol = SHAPES_TOL * max(1.0, float(np.abs(basis).max(initial=0.0)))
            for kb, c in zip(blocks[1:], kmap[1:]):
                if c < 0:
                    continue                    # no such channel there: its weight is 0
                want = basis.copy()
                t = targets.get(int(c))
                if t is not None and len(t.vertex_indices):
                    idx = np.asarray(t.vertex_indices, np.int64)
                    want[idx] += (space.directions(t.deltas) * space.s).astype(np.float32)
                now = MIO.key_positions(kb)
                if np.abs(now - want).max(initial=0.0) > tol:
                    self._keys.append((obj, kb.name, now))
                    MIO.set_key_positions(kb, want)
            self.missing += len(set(targets) - set(kmap.tolist()))
            obj.data.update()
        rig.run_from(arm, "head", dna)
        rt = rig.cached_runtime(arm, "head")
        rt.mesh_keys.update(maps)               # each key's channel in that DNA, by name
        self._original = True

    # ------------------------------------------------------------------ steps

    @property
    def total(self) -> int:
        return len(self.jobs)

    def step(self) -> bool:
        """Render the next tile; False once every tile is rendered."""
        if self.done >= len(self.jobs):
            return False
        cell, side, values, caption = self.jobs[self.done]
        if side == "original" and not self._original:
            self._use_original()
        XU._set_raw(self.arm, values)
        r = self.scene.render
        r.stamp_note_text = caption
        path = self.tmp / f"tile_{self.done:04d}.png"
        r.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        if not path.is_file():
            raise RuntimeError(f"Blender rendered no image for {caption}")
        self.files[(cell, side)] = path
        self.done += 1
        return self.done < len(self.jobs)

    def close(self) -> None:
        """Give back the shape keys, the live rig, the face's pose and the render settings, and remove the tiles'
        folder unless the sheets still need it. Every step runs, even when one fails."""
        if self._closed:
            return
        self._closed = True
        arm = self.arm

        def keys():
            for obj, name, co in reversed(self._keys):
                MIO.set_key_positions(obj.data.shape_keys.key_blocks[name], co)
                obj.data.update()

        def settings():
            first = None
            for owner, attr, old in self._settings:     # in the order they were set, each once: the file format
                try:                                    # first, as it decides which colour depths there are
                    setattr(owner, attr, old)
                except Exception as exc:        # noqa: BLE001 - the others still go back
                    first = first or exc
            if first is not None:
                raise first

        XU._undo([keys, lambda: rig.forget(arm, "head"), lambda: XU._put_pose_state(arm, self.pose), settings,
                  self._hold.close])

    def remove_tiles(self) -> None:
        if self.tmp is not None:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def finish(self) -> list[Path]:
        """Put the scene back, then lay the tiles out and write each sheet."""
        self.close()
        sides = ("original", "edited") if self.pair else ("edited",)
        try:
            for rows, path in zip(CS.sheets(len(self.items)), self.paths):
                cells = [[_load_tile(self.files[(i, s)]) for s in sides] for i in rows]
                CS.write_png(path, CS.compose(cells, self.columns))
        finally:
            self.remove_tiles()
        return self.paths


def _load_tile(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * img.channels, np.float32)
        img.pixels.foreach_get(px)
        return CS.to_tile(px, w, h, img.channels)
    finally:
        bpy.data.images.remove(img)


# --------------------------------------------------------------------------- operator


class MFB_OT_expr_contact_sheet(XU._ExprOp):
    """Render the chosen expressions into one labelled image, saved next to the .blend file: the edited face only,
    or the original and the edited side by side. Esc stops it"""
    bl_idname = "mfb.expr_contact_sheet"
    bl_label = "Render Contact Sheet"
    bl_options = {"REGISTER"}               # it changes nothing in the scene: no undo step

    _sheet = None
    _timer = None

    def _begin(self, context) -> bool:
        if _running is not None:
            self.report({"ERROR"}, "A contact sheet is rendering: wait for it, or press Esc, then try again")
            return False
        try:
            self._sheet = _Sheet(context, self)
        except Refused as exc:
            self.report({"ERROR"}, f"No contact sheet: {exc}")
            return False
        return True

    def _done(self, context) -> set:
        s = self._sheet
        names = ", ".join(p.name for p in s.paths)
        n = len(s.items)
        text = f"Saved {names}: {n} expression{'s' if n != 1 else ''}" + (", original and edited" if s.pair else "")
        level = {"INFO"}
        if s.missing:
            text += f"; {s.missing} shapes of the original DNA have no shape key on the head and don't show"
            level = {"WARNING"}
        XU._st(context).status = text
        self.report(level, text)
        return {"FINISHED"}

    def _failed(self, exc) -> set:
        s = self._sheet
        try:
            s.close()
        finally:
            s.remove_tiles()
        where = s.jobs[min(s.done, len(s.jobs) - 1)][3] if s.jobs else ""
        self.report({"ERROR"}, f"Contact sheet failed at {where}, nothing saved: {exc}")
        return {"CANCELLED"}

    def execute(self, context):
        if not self._begin(context):
            return {"CANCELLED"}
        try:
            while self._sheet.step():
                pass
        except Exception as exc:
            return self._failed(exc)
        return self._finish(context)

    def _finish(self, context) -> set:
        try:
            self._sheet.finish()
        except Exception as exc:
            self.report({"ERROR"}, f"Contact sheet not saved: {exc}")
            return {"CANCELLED"}
        return self._done(context)

    def invoke(self, context, event):
        global _running
        if not self._begin(context):
            return {"CANCELLED"}
        wm = context.window_manager
        _running = self._sheet
        try:
            wm.progress_begin(0, self._sheet.total)
            self._timer = wm.event_timer_add(0.01, window=context.window)
            wm.modal_handler_add(self)
        except BaseException:
            try:
                self._sheet.close()
                self._sheet.remove_tiles()
            finally:
                self._end_modal(context)
            raise
        self._header(context)
        return {"RUNNING_MODAL"}

    def _header(self, context) -> None:
        s = self._sheet
        if context.area is not None:
            context.area.header_text_set(f"Contact sheet: tile {s.done + 1} of {s.total} (Esc to stop)")

    def _end_modal(self, context) -> None:
        global _running
        if _running is self._sheet:
            _running = None
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.area is not None:
            context.area.header_text_set(None)

    def cancel(self, context):
        """Blender ends it itself (another file opened, the window closed): the scene goes back as it was."""
        try:
            if self._sheet is not None:
                self._sheet.close()
                self._sheet.remove_tiles()
        except ReferenceError:              # the character went with the file
            pass
        finally:
            self._end_modal(context)

    def modal(self, context, event):
        if event.type == "ESC":
            try:
                self._sheet.close()
                self._sheet.remove_tiles()
            finally:
                self._end_modal(context)
            self.report({"INFO"}, "Contact sheet stopped: nothing saved, the face is back as it was")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"RUNNING_MODAL"}
        try:
            more = self._sheet.step()
        except Exception as exc:
            self._end_modal(context)
            return self._failed(exc)
        context.window_manager.progress_update(self._sheet.done)
        if more:
            self._header(context)
            return {"RUNNING_MODAL"}
        self._end_modal(context)
        return self._finish(context)


# --------------------------------------------------------------------------- settings and panel


class MFB_ContactSheet(bpy.types.PropertyGroup):
    source: EnumProperty(name="Expressions", default="CHANGED", items=(
        ("BOOKMARKS", "Bookmarks", "One tile per bookmark, named after it"),
        ("CHANGED", "Changed", "The expressions whose shape differs from the DNA the head was assembled from"),
        ("ALL", "All", "Every expression, without the correctives")))
    sides: EnumProperty(name="Layout", default="BOTH", items=(
        ("EDITED", "Edited Only", "Each expression as the head shows it now"),
        ("BOTH", "Original and Edited", "Each expression twice, side by side: as the original DNA poses it, then as "
                                        "the head shows it now")))
    before: EnumProperty(name="Original", default="ASSEMBLED", items=(
        ("ASSEMBLED", "Assembled From", "The DNA file the head was assembled from"),
        ("FILE", "DNA File", "Another DNA file of this head: one saved earlier with Save MetaHuman DNA, say")))
    before_file: StringProperty(name="Original DNA", subtype="FILE_PATH",
                                description="The DNA the original tiles show")
    camera: PointerProperty(type=bpy.types.Object, name="Camera", poll=lambda s, o: o.type == "CAMERA",
                            description="The camera the tiles are rendered through (empty: the scene's camera)")
    engine: EnumProperty(name="Render", default="EEVEE", items=(
        ("EEVEE", "EEVEE", "The scene's EEVEE settings: materials, lights and wrinkle maps"),
        ("WORKBENCH", "Workbench", "A fast draft: the scene's Workbench settings")))
    tile_size: IntProperty(name="Tile Size", default=512, min=64, max=4096, subtype="PIXEL",
                           description="The width and height of each tile")
    columns: IntProperty(name="Columns", default=0, min=0, max=64,
                         description="Expressions per row; 0 makes the sheet about square")


class MFB_PT_expression_contact_sheet(bpy.types.Panel):
    bl_label = "Contact Sheet"
    bl_parent_id = "MFB_PT_expression"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def draw(self, context):
        p = _props(context)
        layout = self.layout
        layout.row(align=True).prop(p, "source", expand=True)
        layout.row(align=True).prop(p, "sides", expand=True)
        if p.sides == "BOTH":
            layout.row(align=True).prop(p, "before", expand=True)
            if p.before == "FILE":
                layout.prop(p, "before_file")
        layout.prop(p, "camera")
        if p.camera is None:
            cam = context.scene.camera
            layout.label(text=f"Using the scene's camera, {cam.name}" if cam else "Pick a camera that sees the face",
                         icon="INFO" if cam else "ERROR")
        layout.row(align=True).prop(p, "engine", expand=True)
        row = layout.row(align=True)
        row.prop(p, "tile_size")
        row.prop(p, "columns")
        layout.operator("mfb.expr_contact_sheet", icon="RENDER_STILL")


CLASSES = (MFB_ContactSheet, MFB_OT_expr_contact_sheet, MFB_PT_expression_contact_sheet)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_contact_sheet = PointerProperty(type=MFB_ContactSheet)


def unregister():
    del bpy.types.Scene.mfb_contact_sheet
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

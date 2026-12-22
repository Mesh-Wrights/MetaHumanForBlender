"""Clean Up DNA Copies: list a folder's DNA files with the .blend files that use them, and move the unused working
copies to `Unused DNA/` next to them (core/dna_cleanup.py reads the files and moves them).

Besides what the .blend files on disk name, the open file and this Blender session count: what the objects name now
(saved or not, pose_ui._named_dna and the Neutral From Mesh record, wrap.PROP_FROM), the DNA the editors hold in
memory, and every DNA file this session has seen an object name or a working copy take (pose_ui._seen), as undo can go
back to any of them. Another Blender can't be asked: the confirm says to close it first.

The scan moves on from a timer, a few hundredths of a second at a time, so Blender stays usable while it reads, and
can be cancelled. In background mode (a script) Scan reads the whole folder before it returns. Opening another file
drops the list: what the session holds has changed.
"""
from __future__ import annotations

import textwrap
import traceback
from pathlib import Path

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty

from ..core import dna_cleanup as D
from . import pose_ui
from .ctx import redraw_3d_views
from .wrap import PROP_FROM

STATUSES = ((D.IN_USE, "In Use", "A .blend file, or this Blender session, uses it", "LINKED"),
            (D.BACKUPS, "Only by Backups", "Only backups (.blend1, ...) use it: kept, so they still open",
             "FILE_BACKUP"),
            (D.UNUSED_STATUS, "Not Used", "None of the files read uses it: Move Unused moves it", "UNLINKED"),
            (D.NOT_COPY, "Not a Working Copy", "Not made by an edit (an original, say): left where it is", "FILE"))
ICONS = {s[0]: s[3] for s in STATUSES}
SHORT = {D.IN_USE: "in use", D.BACKUPS: "backups", D.UNUSED_STATUS: "not used", D.NOT_COPY: "not a copy"}
OPEN_FILE, SESSION = "the open file", "this Blender session (undo can go back to it; free after a restart)"

_scanner: D.Scanner | None = None              # the scan running, if any
_result: D.Scan | None = None                  # the last scan, the list shows


class MFB_PG_dna_file(bpy.types.PropertyGroup):
    name: StringProperty()
    size: StringProperty()
    status: EnumProperty(items=[s[:3] for s in STATUSES])
    detail: StringProperty()


class MFB_PG_dna_cleanup(bpy.types.PropertyGroup):
    folder: StringProperty(
        name="Folder", subtype="DIR_PATH",
        description="The folder whose DNA files to list. Empty: the folder of the open .blend file")
    subfolders: BoolProperty(
        name="Read Sub-folders Too", default=True,
        description="The .blend files in the folders below this one count too: a file saved into a sub-folder still "
                    "uses the copies next to the one it came from")
    files: CollectionProperty(type=MFB_PG_dna_file)
    index: IntProperty()
    summary: StringProperty()
    scanned: StringProperty()                  # the folder the list is of
    message: StringProperty()                  # what the last Move Unused did


def state(context=None):
    return (context or bpy.context).window_manager.mfb_dna_cleanup


def folder_of(st) -> Path | None:
    """The folder to scan: the one given, else the open file's; None when neither."""
    if st.folder.strip():
        return Path(bpy.path.abspath(st.folder.strip()))
    return Path(bpy.data.filepath).parent if bpy.data.filepath else None


def held() -> dict[str, str]:
    """{path key: what holds it} for every DNA file this Blender session needs: what the open file names now, saved
    or not, the DNA the editors read, and any file undo can go back to."""
    out = {k: SESSION for k in pose_ui._seen}
    named = set(pose_ui._named_dna())
    for o in bpy.data.objects:
        record = o.get(PROP_FROM)
        dna = record.get("dna") if hasattr(record, "get") else None
        if isinstance(dna, str) and dna:
            named.add(pose_ui._key(dna))
    named |= {pose_ui._key(path) for path, _ in pose_ui._dna_cache.values()}
    out.update({k: OPEN_FILE for k in named})
    return out


def scanning() -> bool:
    return _scanner is not None


def result() -> D.Scan | None:
    return _result


def _show(st, scan: D.Scan | None) -> None:
    st.files.clear()
    if scan is None:
        st.summary = st.scanned = ""
        return
    for f in scan.files:
        item = st.files.add()
        item.name, item.size, item.status, item.detail = f.name, D.size_text(f.size), f.status, f.detail()
    st.index = min(st.index, max(len(st.files) - 1, 0))
    st.summary = ("Scan cancelled: " if scan.cancelled else "") + scan.summary()
    st.scanned = str(scan.folder)


def _finish(scan: D.Scan) -> None:
    global _result
    D.hold(scan, held())
    _result = scan
    _show(state(), scan)


def _tick():
    global _scanner
    if _scanner is None:
        return None
    try:
        done = _scanner.step(0.05)
    except Exception:                           # a bug: say so, and leave no scan running
        traceback.print_exc()
        _scanner = None
        state().summary = "The scan failed: see the system console"
        redraw_3d_views()
        return None
    if done:
        scan, _scanner = _scanner.result, None
        _finish(scan)
    redraw_3d_views()
    return None if done else 0.01


def _stop() -> None:
    global _scanner
    if _scanner is not None:
        _scanner.cancel()
        _scanner.step()
        _scanner = None
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


# --------------------------------------------------------------------------- operators


class MFB_OT_dna_cleanup_scan(bpy.types.Operator):
    """Read every .blend file and backup in the folder, and list its DNA files with the files that use them. Nothing is
    changed"""
    bl_idname = "mfb.dna_cleanup_scan"
    bl_label = "Scan"

    @classmethod
    def poll(cls, context):
        return _scanner is None

    def execute(self, context):
        global _scanner, _result
        st = state(context)
        folder = folder_of(st)
        if folder is None:
            self.report({"ERROR"}, "Pick a folder, or save the .blend file: its folder is the one scanned")
            return {"CANCELLED"}
        try:
            scanner = D.Scanner(folder, st.subfolders)
        except OSError as exc:
            self.report({"ERROR"}, f"{folder} can't be read: {exc.strerror or exc}" if not isinstance(
                exc, FileNotFoundError) else f"No folder {folder}")
            return {"CANCELLED"}
        _result, st.message = None, ""
        _show(st, None)
        if bpy.app.background:                  # no event loop to run a timer: the whole folder, now
            _finish(scanner.run())
            self.report({"INFO"}, st.summary)
            return {"FINISHED"}
        _scanner = scanner
        bpy.app.timers.register(_tick, first_interval=0.01, persistent=True)
        self.report({"INFO"}, f"Reading {D.plural(len(scanner.blend_paths), '.blend file')} in {folder}")
        return {"FINISHED"}


class MFB_OT_dna_cleanup_cancel(bpy.types.Operator):
    """Stop the scan. Nothing is moved until a scan has read every file"""
    bl_idname = "mfb.dna_cleanup_cancel"
    bl_label = "Cancel"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _scanner is not None

    def execute(self, context):
        _scanner.cancel()
        return {"FINISHED"}


class MFB_OT_dna_cleanup_move(bpy.types.Operator):
    """Move the working copies none of the files read uses to the folder Unused DNA, next to them, ready to delete.
    Nothing is deleted"""
    bl_idname = "mfb.dna_cleanup_move"
    bl_label = "Move Unused"

    @classmethod
    def poll(cls, context):
        return _scanner is None and _result is not None and bool(_result.unused())

    def invoke(self, context, event):
        why = _result.refusal()
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        unused = _result.unused()
        return context.window_manager.invoke_confirm(
            self, event, title="Move Unused DNA Copies", icon="WARNING", confirm_text="Move",
            message=f"Move {D.plural(len(unused), 'DNA copy', 'DNA copies')} "
                    f"({D.size_text(sum(f.size for f in unused))}) to {D.UNUSED}? Close any other Blender with a file "
                    f"of this folder open first: its unsaved changes and undo steps aren't in the files read.")

    def execute(self, context):
        global _result
        st = state(context)
        if _result is None:
            self.report({"ERROR"}, "Click Scan first")
            return {"CANCELLED"}
        try:
            done = D.move_unused(_result, held())
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except OSError as exc:                  # Unused DNA can't be made
            self.report({"ERROR"}, f"{_result.folder / D.UNUSED} can't be made: {exc.strerror or exc}. Nothing moved")
            return {"CANCELLED"}
        gone = {name for name, _, _ in done.moved}
        _result.files = [f for f in _result.files if f.name not in gone]
        left = dict(done.left)
        D.hold(_result, held())
        _show(st, _result)
        for item in st.files:
            if item.name in left:
                item.detail += f"; not moved: {left[item.name]}"
        text = (f"Moved {D.plural(len(done.moved), 'DNA copy', 'DNA copies')} to {D.UNUSED}, "
                f"{D.size_text(done.freed)} to free: delete that folder once you are sure" if done.moved
                else "Nothing moved")
        if done.left:
            text += f". Left: {', '.join(f'{n} ({why})' for n, why in done.left)}"
        st.message = text
        self.report({"WARNING"} if done.left else {"INFO"}, text)
        return {"FINISHED"} if done.moved else {"CANCELLED"}


class MFB_OT_dna_cleanup_open(bpy.types.Operator):
    """Open the folder Unused DNA in the file browser of the system"""
    bl_idname = "mfb.dna_cleanup_open"
    bl_label = "Open Unused DNA"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _result is not None and (_result.folder / D.UNUSED).is_dir()

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=str(_result.folder / D.UNUSED))
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel


def _wrapped(layout, text: str, context, icon: str = "NONE") -> None:
    """Labels for a text too long for one line of the sidebar."""
    width = context.region.width if context.region is not None else 300
    chars = max(24, int(width / (7 * (context.preferences.system.ui_scale or 1.0))))
    for k, line in enumerate(textwrap.wrap(text, chars) or [""]):
        layout.label(text=line, icon=icon if k == 0 else ("BLANK1" if icon != "NONE" else "NONE"))


class MFB_UL_dna_files(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.label(text=item.name, icon=ICONS[item.status])
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=f"{SHORT[item.status]}, {item.size}")


def draw(layout, context) -> None:
    st = state(context)
    layout.label(text="Lists a folder's DNA files and the")
    layout.label(text=".blend files that use them.")
    col = layout.column()
    col.enabled = _scanner is None
    col.prop(st, "folder")
    if not st.folder.strip():
        col.label(text="Empty: the open file's folder" if bpy.data.filepath else "Pick a folder, or save the file",
                  icon="INFO")
    col.prop(st, "subfolders")
    if _scanner is not None:
        frac, name = _scanner.progress()
        _wrapped(layout, f"Reading {name}: {frac * 100:.0f}%", context, icon="SORTTIME")
        layout.operator("mfb.dna_cleanup_cancel", icon="CANCEL")
        return
    layout.operator("mfb.dna_cleanup_scan", icon="VIEWZOOM")
    if st.summary:
        _wrapped(layout, st.summary, context)
    if st.files:
        layout.template_list("MFB_UL_dna_files", "", st, "files", st, "index", rows=5)
        if 0 <= st.index < len(st.files):
            item = st.files[st.index]
            box = layout.box()
            box.label(text=item.name, icon=ICONS[item.status])
            _wrapped(box, item.detail[:1].upper() + item.detail[1:], context)
    if _result is not None:
        unused = _result.unused()
        why = _result.refusal() if unused else ""
        row = layout.row()
        row.enabled = not why
        row.operator("mfb.dna_cleanup_move", icon="FOLDER_REDIRECT",
                     text=f"Move Unused ({len(unused)}, {D.size_text(sum(f.size for f in unused))})" if unused
                     else "Move Unused")
        if why:
            sub = layout.column()
            sub.alert = True
            _wrapped(sub, why, context, icon="ERROR")
        _wrapped(layout, "Not used: by none of the .blend files read. A .blend file in another folder may still use "
                         "one; keep it if in doubt.", context)
    if st.message:
        _wrapped(layout, st.message, context, icon="INFO")
        layout.operator("mfb.dna_cleanup_open", icon="FILE_FOLDER")


class MFB_PT_dna_cleanup(bpy.types.Panel):
    bl_label = "Clean Up DNA Copies"
    bl_idname = "MFB_PT_dna_cleanup"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        draw(self.layout, context)


@bpy.app.handlers.persistent
def _on_load(*_args) -> None:
    """Another file is open: what the session holds has changed, so the list is dropped."""
    global _result
    _stop()
    _result = None
    st = state()
    _show(st, None)
    st.message = ""


CLASSES = (MFB_PG_dna_file, MFB_PG_dna_cleanup, MFB_OT_dna_cleanup_scan, MFB_OT_dna_cleanup_cancel,
           MFB_OT_dna_cleanup_move, MFB_OT_dna_cleanup_open, MFB_UL_dna_files, MFB_PT_dna_cleanup)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mfb_dna_cleanup = PointerProperty(type=MFB_PG_dna_cleanup)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)


def unregister():
    global _result
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    _stop()
    _result = None
    del bpy.types.WindowManager.mfb_dna_cleanup
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

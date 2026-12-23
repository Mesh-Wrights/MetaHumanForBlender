"""Send to Unreal (#94): put the character straight into the Unreal project that is open.

Off until it is turned on in the add-on's preferences (Allow Send to Unreal), and only ever with an Unreal Editor on
this computer (core/unreal_link.py). Send to Unreal finds the editor with the chosen project open, runs Export to
Unreal into <project>/Saved/MetaHumanForBlender/<name>/, and has the editor run ue/mfb_unreal_sync.py on what was
written: the character FBX becomes the skeletal mesh <Folder>/<name>/<name>, the head DNA goes on it, and the
face curves go on <Folder>/<name>/<name>_FaceAnim. Sending again updates the same assets.

The export runs on Blender's main thread, as Export to Unreal does; the editor's import (minutes for a whole
character) is waited for on a thread, and a timer brings the result back, so Blender stays usable. In background
mode (scripts, tests), or with wait=True, the operator waits for it instead.
"""
from __future__ import annotations

import json
import shutil
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import bpy
from bpy.props import BoolProperty, CollectionProperty, PointerProperty, StringProperty

from ..core import unreal_link as L
from . import export_ue

SYNC_SCRIPT = Path(__file__).resolve().parents[1] / "ue" / "mfb_unreal_sync.py"
MANIFEST_FORMAT = "mfb_unreal_sync"     # what ue/mfb_unreal_sync.py reads (its FORMAT and VERSION)
MANIFEST_VERSION = 1
MANIFEST = "send.json"
RESULT = "send_result.json"
STAGING = ("Saved", "MetaHumanForBlender")    # under the Unreal project's root
DEFAULT_FOLDER = "/Game/MetaHumanForBlender"
FACE_ANIM_SUFFIX = "_FaceAnim"            # ue/mfb_unreal_sync.py's FACE_ANIM_SUFFIX
DISCOVER_SECONDS = 1.0

# test hooks: the multicast group, bind address and time-to-live the link uses (the defaults are Unreal's)
LINK = {"group": L.GROUP, "bind": L.BIND, "ttl": L.TTL}


def allowed(context=None) -> bool:
    """Whether Send to Unreal is turned on: in the add-on's preferences, or, for a script that imports the add-on
    without enabling it, on the window manager."""
    from . import menu
    prefs = menu._prefs()
    if prefs is not None:
        return bool(prefs.allow_unreal_sync)
    return bool((context or bpy.context).window_manager.mfb_allow_unreal_sync)


def file_name(arm) -> str:
    """The name Export to Unreal gives the files (export_ue.export_unreal), and Send to Unreal the assets."""
    return arm.name.removesuffix("_head_rig").removesuffix("_body_rig").removesuffix("_rig")


def content_folder(st, name: str) -> str:
    """The content folder a character goes to: Folder/<name>."""
    return f"{st.folder.rstrip('/')}/{name}"


# --------------------------------------------------------------------------- one send

@dataclass
class Job:
    """A send in progress: what was exported, and what the editor is asked to do with it."""
    rig: str
    name: str
    folder: str
    editor: L.Editor
    staging: Path
    command: str
    exported: export_ue.Exported
    started: float = field(default_factory=time.monotonic)
    result: dict | None = None
    error: str = ""
    done: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)


def find_editor(st) -> L.Editor:
    """The editor to send to (Unreal Project, or the only one open). LinkError says why there is none."""
    editors = L.discover(DISCOVER_SECONDS, **LINK)
    return L.choose(editors, st.project.strip())


def prepare(context, arm, st) -> Job:
    """Find the editor, check the settings, export, and write the manifest. Raises export_ue.Refused or
    L.LinkError, with nothing written for a refusal before the export."""
    name = file_name(arm)
    why = L.asset_name_problem(name)
    if why:
        raise export_ue.Refused(f"The assets are named after {arm.name}, and {why}: rename the rig. "
                                f"Nothing was sent")
    why = L.folder_problem(content_folder(st, name)) if st.folder.strip() else "no Folder is set"
    if why:
        raise export_ue.Refused(f"Folder: {why}. Nothing was sent")
    if not (st.character or st.dna or st.animation):
        raise export_ue.Refused("Turn on Character FBX, DNA Files or Face Animation Curves: nothing to send")
    editor = find_editor(st)
    if not editor.project_root:
        raise L.LinkError(f"Unreal ({editor.label()}) didn't say where its project is: nothing was sent")
    staging = Path(editor.project_root).joinpath(*STAGING, name)
    for old in (MANIFEST, RESULT):
        (staging / old).unlink(missing_ok=True)
    done = export_ue.export_unreal(context, arm, staging, character=st.character, animation=st.animation,
                                   dna=st.dna)
    files = set(done.files)
    if not files:
        raise export_ue.Refused(f"Export to Unreal had nothing to write for {arm.name}: nothing was sent")
    shutil.copy(SYNC_SCRIPT, staging / SYNC_SCRIPT.name)

    def path(file):
        return str(staging / file) if file in files else None

    manifest = {"format": MANIFEST_FORMAT, "version": MANIFEST_VERSION, "name": name,
                "folder": content_folder(st, name), "fbx": path(f"{name}.fbx"),
                "extra_part": path(f"{name}_extra_part.fbx"),
                "head_dna": path(f"{name}_head.dna"), "body_dna": path(f"{name}_body.dna"),
                "face_curves": path(f"{name}_face_curves.json"),
                "face_script": path(export_ue.UE_SCRIPT.name), "result": str(staging / RESULT),
                "blender_file": bpy.data.filepath, "rig": arm.name}
    (staging / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    command = L.run_script_command(str(staging / SYNC_SCRIPT.name), "sync", str(staging / MANIFEST))
    return Job(arm.name, name, manifest["folder"], editor, staging, command, done)


def run(job: Job) -> None:
    """The network part (no bpy, so it can run on a thread): ask the editor to run the script, wait, and read
    the result file it writes. Fills job.result or job.error, then sets job.done."""
    try:
        with L.Connection(job.editor, cancelled=job.cancel.is_set, **LINK) as link:
            answer = link.run(job.command)
        result_file = job.staging / RESULT
        if result_file.exists():
            job.result = json.loads(result_file.read_text(encoding="utf-8"))
        else:     # the script didn't get as far as writing its result: what the editor logged says why
            said = L.errors(answer) or [str(answer.get("result") or "no result")]
            job.error = "Unreal couldn't run the import script: " + " / ".join(said)[:600]
    except L.LinkError as exc:
        job.error = str(exc)
    except (OSError, ValueError) as exc:
        job.error = f"Can't read Unreal's answer ({exc})"
    except Exception as exc:        # anything else still has to end the send
        job.error = f"{type(exc).__name__}: {exc}"
    finally:
        job.done = True


def outcome(job: Job) -> tuple:
    """(level for report(), the status bar message, [(level, line)] for the panel)."""
    seconds = time.monotonic() - job.started
    lines = [("INFO", f"{job.rig} to {job.editor.label()}, {job.folder}")]
    lines += [("WARNING", w) for w in job.exported.warnings]
    if job.error:
        return "ERROR", job.error, lines + [("ERROR", job.error)]
    r = job.result or {}
    lines += [("WARNING", w) for w in r.get("warnings") or []]
    if not r.get("ok"):
        why = r.get("error") or "Unreal didn't say what went wrong"
        return "ERROR", why, lines + [("ERROR", why)]
    sent = r.get("sent") or []
    lines += [("OK", s) for s in sent]
    lines.append(("OK", f"Done in {seconds:.0f} s"))
    msg = f"Sent {job.rig} to {job.editor.label()}: {'; '.join(sent) or 'nothing changed'}"
    return ("WARNING" if any(lv == "WARNING" for lv, _ in lines) else "INFO"), msg, lines


def _show(st, lines, when="") -> None:
    st.lines.clear()
    for level, text in lines:
        item = st.lines.add()
        item.level, item.text = level, text
    st.when = when or time.strftime("%H:%M")


_RUNNING: list = []      # the send in progress, at most one


def running() -> Job | None:
    """The send Unreal is still working on. One whose wait ended without its operator (another file opened
    while it ran) doesn't count once its thread is done, so it can't block the next send."""
    return _RUNNING[0] if _RUNNING and not _RUNNING[0].done else None


# --------------------------------------------------------------------------- operators

class MFB_OT_send_to_unreal(bpy.types.Operator):
    """Export the character and have the Unreal Editor that is open import it, updating what an earlier send made"""
    bl_idname = "mfb.send_to_unreal"
    bl_label = "Send to Unreal"
    bl_options = {"REGISTER"}

    armature: StringProperty(options={"SKIP_SAVE"})
    wait: BoolProperty(name="Wait", options={"SKIP_SAVE", "HIDDEN"},
                       description="Wait for Unreal before returning (always, in background mode)")

    _timer = None
    _job = None

    def _rig(self, context):
        arm = bpy.data.objects.get(self.armature) if self.armature else None
        if arm is not None:
            return arm
        from .unreal_check import picked
        return picked(context) or export_ue.first_rig(context.scene)

    def _start(self, context):
        """Checks, finds the editor and exports. The job, or None after reporting why not."""
        st = context.scene.mfb_unreal_sync
        if not allowed(context):
            self.report({"ERROR"}, "Send to Unreal is off: turn on Allow Send to Unreal in the add-on's "
                                   "Preferences first")
            return None
        if running() is not None:
            self.report({"ERROR"}, "A send to Unreal is still running: wait for it, or press Esc to stop it")
            return None
        arm = self._rig(context)
        if arm is None:
            self.report({"ERROR"}, "No assembled character found")
            return None
        try:
            job = prepare(context, arm, st)
        except (export_ue.Refused, L.LinkError) as exc:
            _show(st, [("ERROR", str(exc))])
            self.report({"ERROR"}, str(exc))
            return None
        except (OSError, RuntimeError) as exc:
            why = f"The export stopped ({exc}): nothing was sent"
            _show(st, [("ERROR", why)])
            self.report({"ERROR"}, why)
            return None
        _show(st, [("INFO", f"Sending {arm.name} to {job.editor.label()}…")])
        return job

    def _end(self, context, job) -> set:
        level, msg, lines = outcome(job)
        _show(context.scene.mfb_unreal_sync, lines)
        self.report({level}, msg)
        return {"CANCELLED"} if level == "ERROR" else {"FINISHED"}

    def execute(self, context):
        job = self._start(context)
        if job is None:
            return {"CANCELLED"}
        run(job)
        return self._end(context, job)

    def invoke(self, context, event):
        if bpy.app.background or self.wait:
            return self.execute(context)
        job = self._start(context)
        if job is None:
            return {"CANCELLED"}
        _RUNNING[:] = [job]
        self._job = job
        threading.Thread(target=run, args=(job,), daemon=True, name="mfb-send-to-unreal").start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        job = self._job
        if job is None or (_RUNNING and _RUNNING[0] is not job):
            return self._stop(context, {"CANCELLED"})
        if event.type == "ESC" and event.value == "PRESS" and not job.cancel.is_set():
            job.cancel.set()           # the thread notices within half a second
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if not job.done:
            for area in context.screen.areas if context.screen else []:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
            return {"PASS_THROUGH"}
        return self._stop(context, self._end(context, job))

    def _stop(self, context, ret):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if _RUNNING and _RUNNING[0] is self._job:
            _RUNNING.clear()
        self._job = None
        return ret


class MFB_OT_find_unreal(bpy.types.Operator):
    """List the Unreal Editors open on this computer with Remote Execution on, and pick the project when only
    one is open"""
    bl_idname = "mfb.find_unreal"
    bl_label = "Find Unreal"

    def execute(self, context):
        st = context.scene.mfb_unreal_sync
        if not allowed(context):
            self.report({"ERROR"}, "Send to Unreal is off: turn on Allow Send to Unreal in the add-on's "
                                   "Preferences first")
            return {"CANCELLED"}
        try:
            editors = [e for e in L.discover(DISCOVER_SECONDS, **LINK) if e.project_name]
        except L.LinkError as exc:
            _show(st, [("ERROR", str(exc))])
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not editors:
            try:
                L.choose([])
            except L.LinkError as exc:
                _show(st, [("ERROR", str(exc))])
                self.report({"WARNING"}, str(exc))
            return {"FINISHED"}
        if len(editors) == 1:
            st.project = editors[0].project_name
        _show(st, [("OK", f"Open: {e.label()}") for e in editors])
        self.report({"INFO"}, "Open in Unreal: " + ", ".join(e.label() for e in editors))
        return {"FINISHED"}


# --------------------------------------------------------------------------- settings and panel

class MFB_SyncLine(bpy.types.PropertyGroup):
    level: StringProperty()
    text: StringProperty()


class MFB_UnrealSync(bpy.types.PropertyGroup):
    project: StringProperty(
        name="Unreal Project",
        description="The name of the Unreal project to send to (Find Unreal fills it in). Empty: the only Unreal "
                    "Editor that is open")
    folder: StringProperty(
        name="Folder", default=DEFAULT_FOLDER,
        description="The content folder in Unreal: each character goes into a folder of its own in it, named after "
                    "the character")
    character: BoolProperty(name="Character FBX", default=True,
                            description="Import the character as the skeletal mesh <name>")
    dna: BoolProperty(name="DNA", default=True,
                      description="Put the head DNA on the skeletal mesh, for RigLogic")
    animation: BoolProperty(name="Face Animation", default=True,
                            description="Add the face curves of the scene's frames to <name>_FaceAnim")
    lines: CollectionProperty(type=MFB_SyncLine)
    when: StringProperty()


_ICONS = {"OK": "CHECKMARK", "WARNING": "ERROR", "ERROR": "CANCEL", "INFO": "INFO"}


class MFB_PT_send_to_unreal(bpy.types.Panel):
    bl_label = "Send to Unreal"
    bl_idname = "MFB_PT_send_to_unreal"
    bl_parent_id = "MFB_PT_export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        st = context.scene.mfb_unreal_sync
        if not allowed(context):
            col = layout.column(align=True)
            col.label(text="Puts the character in the Unreal", icon="INFO")
            col.label(text="project open on this computer.")
            col.label(text="Turn it on in the Preferences.")
            layout.operator("preferences.addon_show", text="Open Preferences", icon="PREFERENCES").module = \
                __package__.rsplit(".", 1)[0]
            return
        row = layout.row(align=True)
        row.prop(st, "project")
        row.operator("mfb.find_unreal", text="", icon="VIEWZOOM")
        layout.prop(st, "folder")
        row = layout.row(align=True)
        row.prop(st, "character", toggle=True)
        row.prop(st, "dna", toggle=True)
        row.prop(st, "animation", toggle=True)
        job = running()
        if job is not None:
            box = layout.box()
            box.label(text=f"Unreal is importing {job.rig}… "
                           f"({time.monotonic() - job.started:.0f} s)", icon="TIME")
            box.label(text="Esc stops waiting; Unreal still finishes.")
        else:
            layout.operator("mfb.send_to_unreal", icon="EXPORT").armature = ""
        if st.lines:
            box = layout.box()
            box.label(text=f"Last send ({st.when})")
            width = max(20, int(context.region.width / (7 * context.preferences.system.ui_scale))) \
                if context.region else 40
            for ln in st.lines:
                col = box.column(align=True)
                col.alert = ln.level == "ERROR"
                parts = textwrap.wrap(ln.text, width) or [""]
                col.label(text=parts[0], icon=_ICONS.get(ln.level, "INFO"))
                for part in parts[1:]:
                    col.label(text=part, icon="BLANK1")


CLASSES = (MFB_SyncLine, MFB_UnrealSync, MFB_OT_send_to_unreal, MFB_OT_find_unreal, MFB_PT_send_to_unreal)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_unreal_sync = PointerProperty(type=MFB_UnrealSync)
    bpy.types.WindowManager.mfb_allow_unreal_sync = BoolProperty(
        name="Allow Send to Unreal", default=False,
        description="For a script that imports the add-on without enabling it: the add-on's preference")


def unregister():
    job = running()
    if job is not None:
        job.cancel.set()
    _RUNNING.clear()
    del bpy.types.WindowManager.mfb_allow_unreal_sync
    del bpy.types.Scene.mfb_unreal_sync
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

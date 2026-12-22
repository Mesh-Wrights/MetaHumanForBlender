"""Batch Export: Export to Unreal on a list of .blend files, with the same settings, each into a folder of its own.

Each file is exported by a Blender of its own, started in the background, one file after the other: the file open in
the window is never touched, and a crash loses one character. That Blender starts from factory settings, so no other
add-on and no script of the file runs. It imports this add-on from the folder the running one was loaded from,
registers it and then opens the file, so the add-on's load_post handlers run as they do in a window. It finds the
file's one character (find_character) and runs export_ue.export_unreal into a staging folder, next to the
character's folder. The files move into the character's folder only once the whole export has worked (commit): a
failed or cancelled export leaves the files of an earlier one as they were. A file still exporting after the Time
Limit is stopped and fails; one that doesn't end when stopped holds the batch until it does (poll), for a minute at
most, then is watched until it ends (_orphans), its staging folder kept until then. That Blender ends with the one
that started it (a Windows job object, and its own watch on that Blender, set before anything else: without the
watch it doesn't export), runs at a lower priority and asks for one thread fewer than the processor has. The folders
a batch works in are named after the Blender that runs it and hold a note of who made them (OWNER: a digest of the
machine's name and id, and the process), so a batch that starts removes those that a Blender of this machine left
when it crashed or was killed (sweep); never a backup, which holds a character's earlier files, nor a folder it
can't tell is one of those.

The list and the settings are kept in the add-on's preferences, which Blender saves with its own. When the add-on runs
from a script without being enabled, they are kept on the window manager, for the session. A batch moves on from a
timer, so Blender stays usable while it runs. In background mode (a script), Export All runs the whole batch before it
returns.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import export_ue
from .ctx import redraw_3d_views
from .penetration import FOLLOW_BODY

ADDON_DIR = Path(__file__).resolve().parents[1]      # the add-on's package folder, which the background Blender imports
STAGING = ".mfb_batch_"                              # the staging and backup folders' prefix, in the output folder
BACKUP = "backup_"                                   # after STAGING, a backup's: the earlier files of a character
STOP_WAIT = 2.0                                      # seconds to wait for a Blender just stopped
STOP_GIVE_UP = 60.0                                  # and to hold the batch, before _orphans watches it instead
WORK = "mfb_batch_"                                  # the prefix of a batch's work folder, in the temporary folder
TIME_LIMIT = 30 * 60.0                               # seconds a file may take by default
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000             # Windows

STATUSES = (
    ("NONE", "Not Exported", "Not exported yet", "RADIOBUT_OFF", 0),
    ("WAITING", "Waiting", "Waits for its turn", "TIME", 1),
    ("RUNNING", "Exporting", "Being exported", "SORTTIME", 2),
    ("DONE", "Done", "Exported", "CHECKMARK", 3),
    ("WARNINGS", "Done with Warnings", "Exported: read the warnings", "ERROR", 4),
    ("FAILED", "Failed", "Not exported: read the reason", "CANCEL", 5),
    ("CANCELLED", "Cancelled", "Not exported: the batch was cancelled", "X", 6),
)
_LABELS = {s[0]: s[1] for s in STATUSES}
_ICONS = {s[0]: s[3] for s in STATUSES}



class Refused(Exception):
    """Why the batch can't start. Nothing was written."""


class Stuck(OSError):
    """A commit failed, and some earlier files couldn't go back: they are in the backup folder the message names."""


# ---------------------------------------------------------------- the list and the settings

def _prefs_batch():
    """The list and the settings in the add-on's preferences, or None when the add-on isn't enabled (a script that
    imports it)."""
    from . import menu
    prefs = menu._prefs()
    return getattr(prefs, "batch", None) if prefs is not None else None


def settings(context=None):
    """The list and the settings: those of the add-on's preferences, else the window manager's."""
    found = _prefs_batch()
    return found if found is not None else (context or bpy.context).window_manager.mfb_batch


def _touch(self=None, context=None) -> None:
    """The list or the settings changed: have Blender save its preferences, which hold them (Auto-Save Preferences
    saves them when Blender quits)."""
    if _prefs_batch() is not None:
        bpy.context.preferences.is_dirty = True


def _directory_set(self, context) -> None:
    """The settings are kept for every file, so a folder given relative to the open file (//, as the file browser
    gives it) is kept as the full path it names now. With the open file not saved, it stays relative, and the batch
    refuses it (plan)."""
    raw = self.directory
    if raw.startswith("//") and bpy.data.filepath:
        full = os.path.normpath(bpy.path.abspath(raw))
        if raw.endswith(("/", "\\")):
            full = os.path.join(full, "")
        self.directory = full                  # runs this again, with nothing left to change
        return
    _touch()


class MFB_PG_batch_file(bpy.types.PropertyGroup):
    """A .blend file of the list, the folder its character goes to, and how its last export went."""
    path: StringProperty(name="File", subtype="FILE_PATH")
    folder: StringProperty(
        name="Folder", update=_touch,
        description="The character's folder in the output folder. Keep the name from one export to the next "
                    "(Ada for Ada_v12.blend, say), and give each file a folder of its own")
    status: EnumProperty(name="Status", items=STATUSES, default="NONE")
    message: StringProperty(name="Message")     # what was written, then the warnings; or why it failed. One per line


class MFB_PG_batch(bpy.types.PropertyGroup):
    files: CollectionProperty(type=MFB_PG_batch_file)
    index: IntProperty(name="File", update=_touch)
    directory: StringProperty(
        name="Output Folder", subtype="DIR_PATH", update=_directory_set,
        description="Each character gets a folder in it, named in the list. A path relative to the open file is "
                    "kept as the full path it names when it is set")
    dna: BoolProperty(name="DNA Files", default=True, update=_touch)
    character: BoolProperty(name="Character FBX", default=True, update=_touch)
    animation: BoolProperty(
        name="Face Animation Curves", default=True, update=_touch,
        description="Bake each character's face animation, over its file's frame range unless Same Frames for "
                    "All is on")
    skeleton: EnumProperty(name="Skeleton", items=export_ue.SKELETONS, default="FULL", update=_touch)
    lod_files: BoolProperty(
        name="LOD Files", update=_touch,
        description="Write each lower level of detail (garment LODs, and the character's LOD meshes) to "
                    "<name>_LOD<n>.fbx, for LOD Import in Unreal. Off: garment LODs are left out")
    same_frames: BoolProperty(
        name="Same Frames for All", update=_touch,
        description="Bake the face curves of every file over the frames below, instead of each file's own range")
    frame_start: IntProperty(name="Start", default=1, min=0, update=_touch)
    frame_end: IntProperty(name="End", default=250, min=0, update=_touch)
    time_limit: FloatProperty(
        name="Time Limit per File", default=TIME_LIMIT, min=0.0, soft_max=4 * 3600.0, step=6000,
        subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE", update=_touch,
        description="A file still exporting after this long is stopped, and fails: a Blender that hangs doesn't "
                    "hold up the batch. 0: no limit")


def _key(path: str) -> str:
    """A path as the file system compares it."""
    return os.path.normcase(os.path.abspath(bpy.path.abspath(path)))


def _same_file(a: str, b: str) -> bool:
    """Whether two paths name the same file: through a link or a junction too, when both exist."""
    try:
        return os.path.samefile(bpy.path.abspath(a), bpy.path.abspath(b))
    except (OSError, ValueError):
        return _key(a) == _key(b)


def add_files(context, paths) -> tuple[int, int]:
    """Add .blend files to the list, each with a folder named after it. Returns (added, already listed)."""
    st = settings(context)
    have = [f.path for f in st.files]
    added = known = 0
    for p in paths:
        p = Path(os.path.abspath(bpy.path.abspath(str(p))))     # not resolve(): it turns a mapped drive into a UNC path
        if p.suffix.lower() != ".blend":
            continue
        if any(_same_file(str(p), h) for h in have):
            known += 1
            continue
        item = st.files.add()
        item.name = p.name                                       # what the list's filter searches
        item.path = str(p)
        item.folder = p.stem
        have.append(str(p))
        added += 1
    if added:
        st.index = len(st.files) - 1
    _touch()
    return added, known


def folder_problem(name: str) -> str:
    """Why a folder name can't be used, or ""."""
    n = name.strip()
    if not n:
        return "no folder name"
    why = export_ue.name_problem(n)
    if why:
        return why.replace("name a file", "name a folder")
    if n.startswith(STAGING):
        return f"{n!r} starts like the folders Batch Export works in"
    return ""


def _real(path) -> str:
    """Where a path leads, through links and junctions, as the file system compares it."""
    return os.path.normcase(os.path.realpath(path))


def destination_problem(out: Path, folder: str) -> str:
    """Why a character's folder in the output folder can't be its own, or "": a link or a junction there leads
    somewhere else, or a file is where the folder goes."""
    final = out / folder
    if os.path.dirname(_real(final)) != _real(out):
        return f"{final} leads to {os.path.realpath(final)}, outside {out}"
    if os.path.lexists(final) and not final.is_dir():
        return f"{final} is a file, where the folder {folder} goes"
    return ""


def clashes(st) -> dict:
    """{folder, as the file system compares it: the names of the files that write to it}, for folders two or more
    files of the list share."""
    by = {}
    for f in st.files:
        by.setdefault(os.path.normcase(f.folder.strip()).casefold(), []).append(Path(f.path).name)
    return {k: v for k, v in by.items() if len(v) > 1 and k}


# ---------------------------------------------------------------- what a batch leaves behind

OWNER = ".mfb_batch_owner.json"      # in each staging and work folder: who made it
_NAME = r"([0-9]{1,10})_[a-z0-9_]{8}"     # after the prefix: the process id, then tempfile's 8 random characters


def _machine_id() -> str:
    """What tells this machine from another one with the same name: Windows' MachineGuid, Linux's machine-id, else
    the network card's address. "" when there is none."""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)) as key:
                return str(winreg.QueryValueEx(key, "MachineGuid")[0]).strip().casefold()
        except OSError:
            return ""
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            found = Path(path).read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            continue
        if found:
            return found.casefold()
    node = uuid.getnode()
    return "" if node >> 40 & 1 else f"{node:012x}"      # a random number, when the address can't be had


_HOST = None


def _host() -> str:
    """This machine, as OWNER names it: a digest of its name and its id, of this use only, so that a note in a shared
    folder tells neither. "" when it can't be told apart, which no folder is then swept for."""
    global _HOST
    if _HOST is None:
        machine = _machine_id()
        _HOST = hashlib.sha256(f"mfb batch export owner\n{platform.node().casefold()}\n{machine}".encode()
                               ).hexdigest()[:32] if machine else ""
    return _HOST


def _alive(pid: int):
    """Whether a process of that id runs on this machine: True, False, or None when that can't be told (a process
    that took the id of one that ended counts as running)."""
    if not 0 < pid < 2 ** 32:
        return None
    try:
        if os.name == "nt":
            import ctypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = ctypes.c_void_p
            handle = kernel.OpenProcess(0x1000, False, ctypes.c_ulong(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ctypes.get_last_error()
                return False if error == 87 else (True if error == 5 else None)   # no such process / not ours
            try:
                code = ctypes.c_ulong()
                if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                    return None
                return code.value == 259                                 # STILL_ACTIVE
            finally:
                kernel.CloseHandle(ctypes.c_void_p(handle))
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError, OverflowError, TypeError, AttributeError):
        return None


_in_use: set = set()          # the folders the batches of this Blender work in now


def _mkdtemp(prefix: str, where=None) -> Path:
    """A folder of a batch, named after this process, holding OWNER: what sweep needs to tell it is ours."""
    path = Path(tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}_", dir=where))
    _in_use.add(str(path))
    try:
        (path / OWNER).write_text(json.dumps({"format": 1, "host": _host(), "pid": os.getpid(), "kind": prefix}),
                                  encoding="utf-8")
    except OSError:
        pass                                   # it can't be swept then: only left behind
    return path


def _stale(path: Path, prefix: str) -> bool:
    """Whether `path` is a folder a batch made, on this machine, for a Blender that has ended (or this one, outside
    its batches): its name has the form _mkdtemp gives, and its OWNER says so. Anything else is not ours to remove."""
    found = re.fullmatch(re.escape(prefix) + _NAME, path.name)
    if found is None or str(path) in _in_use or path.is_symlink() or not path.is_dir():
        return False
    pid = int(found.group(1))
    try:
        owner = json.loads((path / OWNER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not _host() or not isinstance(owner, dict) or (owner.get("format"), owner.get("host"), owner.get("pid"),
                                                      owner.get("kind")) != (1, _host(), pid, prefix):
        return False
    return pid == os.getpid() or _alive(pid) is False


def sweep(out: Path) -> list[str]:
    """Remove what batches left behind when their Blender crashed or was killed: staging folders in `out` and work
    folders in the temporary folder, made on this machine (another one may be exporting to a shared folder), by a
    Blender known to have ended, or by this one outside its batches. A backup is never removed: it holds a
    character's earlier files. Returns the folders removed; never raises."""
    gone = []
    for where, prefix in ((Path(out), STAGING), (Path(tempfile.gettempdir()), WORK)):
        try:
            found = [p for p in where.iterdir() if p.name.startswith(prefix)]
        except OSError:
            continue
        for p in found:
            try:
                if _stale(p, prefix):
                    _remove(p)
                    if not p.exists():
                        gone.append(str(p))
            except Exception:                   # a folder it can't tell about is left
                continue
    return gone


def _job_object():
    """A Windows job object that ends the processes in it when the last handle to it closes: when this Blender
    ends, however it ends. Made once; None where there is none."""
    global _JOB
    if _JOB is not None or os.name != "nt":
        return _JOB or None
    try:
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Counters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount",
                                                         "OtherOperationCount", "ReadTransferCount",
                                                         "WriteTransferCount", "OtherTransferCount")]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", Counters),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel.CloseHandle(ctypes.c_void_p(job))
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
        _JOB = (kernel, job)
    except (OSError, AttributeError, ValueError) as exc:
        print(f"Batch Export: no job object ({exc}): a Blender exporting a file won't end with this one")
        _JOB = False
    return _JOB or None


_JOB = None


def _tie(proc) -> bool:
    """Put a Blender just started in the job object, so it ends with this one (Windows). False if it couldn't be:
    its own watch on this Blender (_watch_parent) still ends it."""
    job = _job_object()
    handle = getattr(proc, "_handle", None)
    if job is None or handle is None:
        return False
    import ctypes
    kernel, obj = job
    if not kernel.AssignProcessToJobObject(ctypes.c_void_p(obj), ctypes.c_void_p(int(handle))):
        print(f"Batch Export: the Blender exporting a file isn't in the job object ({ctypes.get_last_error()}): its "
              f"watch on this Blender ends it")
        return False
    return True


_WATCH = None                 # in the background Blender: "" once it watches the Blender that started it, else why not


def _watch_parent(job: dict) -> str:
    """In the background Blender, before anything else: end when the Blender that started it ends. On Windows, a
    thread waits on that process (besides the job object, which can't always be had); elsewhere, a thread checks
    every second that it is still the parent (or, with a launcher between them, that it still runs). Returns ""
    when it watches, else why it can't, and then the export doesn't run (child_main): a Blender that wouldn't end
    with this one is never left exporting."""
    global _WATCH
    if _WATCH is not None:
        return _WATCH
    parent = job.get("parent", 0)
    if not isinstance(parent, int) or not 0 < parent < 2 ** 32:
        _WATCH = f"no Blender to watch ({parent!r})"
        return _WATCH
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, ctypes.c_ulong(parent))      # SYNCHRONIZE
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:                                                         # it has ended already
                os._exit(1)
            _WATCH = f"it can't watch the Blender that started it (Windows error {error})"
            return _WATCH

        def watch():
            kernel.WaitForSingleObject(ctypes.c_void_p(handle), ctypes.c_ulong(0xFFFFFFFF))   # INFINITE, GIL let go
            os._exit(1)
    elif os.getppid() == parent:      # started by it: another process becomes the parent as soon as it exits

        def watch():
            while os.getppid() == parent:
                time.sleep(1.0)
            os._exit(1)
    else:                             # a launcher stands between them: the process itself, while it can be told
        if _alive(parent) is False:
            os._exit(1)

        def watch():
            while _alive(parent) is not False:
                time.sleep(1.0)
            os._exit(1)
    threading.Thread(target=watch, name="mfb-batch-parent", daemon=True).start()
    _WATCH = ""
    return _WATCH


# ---------------------------------------------------------------- the character of a file

def find_character(scene) -> tuple:
    """(the file's one character rig, "") or (None, why its character can't be batch exported, and what to do).

    The characters are the assembled rigs (export_ue.is_character_rig) in a scene or linked from another file; a split
    head rig (Combine Skeletons off) belongs to the body rig it follows. Batch Export takes a file with one character,
    on one rig, local to the file and in the scene the file opens on: never another rig in its place.
    """
    rigs = [o for o in bpy.data.objects if export_ue.is_character_rig(o) and (o.users_scene or o.library)]
    leaders = {}
    for o in rigs:
        for pb in o.pose.bones if o.pose else ():
            for c in pb.constraints:
                target = getattr(c, "target", None)
                if c.name.startswith(FOLLOW_BODY) and target is not None and target != o and target in rigs:
                    leaders[o] = target
    characters = [o for o in rigs if o not in leaders]
    if not characters:
        return None, ("No assembled character in this file: Batch Export exports the character the Character "
                      "Assembler built in each file")
    if len(characters) > 1:
        names = ", ".join(sorted(o.name for o in characters))
        return None, (f"{len(characters)} characters in this file ({names}): Batch Export takes one per file. Keep "
                      f"each character in a file of its own, or export them one at a time with Export to Unreal")
    arm = characters[0]
    heads = sorted(o.name for o, leader in leaders.items() if leader == arm)
    if heads:
        return None, (f"Two rigs, {arm.name} and {heads[0]} (assembled with Combine Skeletons off): Export to "
                      f"Unreal would take the body rig and leave out the head DNA and the face animation. Assemble "
                      f"the character again with Combine Skeletons on")
    if arm.library is not None or arm.override_library is not None:
        ref = arm.override_library.reference if arm.override_library is not None else None
        lib = arm.library or (ref.library if ref is not None else None)
        where = bpy.path.abspath(lib.filepath, library=lib.library) if lib is not None else "another file"
        return None, f"{arm.name} is linked from {where}: add that file to the list instead"
    if scene.objects.get(arm.name) != arm:
        where = ", ".join(sorted(s.name for s in arm.users_scene))
        return None, (f"{arm.name} is in the scene {where}, not in {scene.name}, the scene the file opens on: show "
                      f"{where} in the window and save the file")
    return arm, ""


# ---------------------------------------------------------------- in the background Blender

# What the background Blender runs: import the add-on from where the running one was loaded, register it, then export.
_BOOT = """\
import importlib, json, sys
with open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8") as f:
    job = json.load(f)
sys.path.insert(0, job["addon_parent"])
be = importlib.import_module(job["addon"] + ".blender.batch_export")
be._watch_parent(job)
importlib.import_module(job["addon"]).register()
be.child_main(job)
"""


def command(binary: str, job_file: Path) -> list[str]:
    """The command line of the background Blender that exports one file, with one thread fewer than the processor
    has."""
    threads = max(1, (os.cpu_count() or 2) - 1)
    return [binary, "-b", "--factory-startup", "--threads", str(threads), "--python-exit-code", "1",
            "--python-expr", _BOOT, "--", str(job_file)]


def _child_export(job: dict) -> dict:
    try:
        bpy.ops.wm.open_mainfile(filepath=job["blend"])
    except RuntimeError as exc:
        return {"ok": False, "reason": f"Blender can't open the file ({str(exc).strip().splitlines()[-1]})"}
    context = bpy.context
    arm, why = find_character(context.scene)
    if arm is None:
        return {"ok": False, "reason": why}
    o = job["options"]
    try:
        done = export_ue.export_unreal(context, arm, job["staging"], character=o["character"],
                                       animation=o["animation"], dna=o["dna"], skeleton=o["skeleton"],
                                       frame_start=o["frame_start"], frame_end=o["frame_end"],
                                       lod_files=bool(o.get("lod_files", False)))
    except export_ue.Refused as exc:
        return {"ok": False, "reason": str(exc)}
    return {"ok": True, "armature": arm.name, "written": done.written, "warnings": done.warnings,
            "files": done.files}


def child_main(job: dict) -> None:
    """In the background Blender: open the file, find its character, export it into the staging folder, and write
    what happened to job["result"], last, so a result there is an export that ended. It ends with the Blender that
    started it (if it can't watch that Blender, it doesn't export), and runs at a lower priority (on Windows, that
    Blender starts it so)."""
    unwatched = _watch_parent(job)
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass
    try:
        if unwatched:
            result = {"ok": False, "reason": f"Not exported: the Blender that would export it wouldn't end with this "
                                             f"one, as {unwatched}"}
        else:
            result = _child_export(job)
    except Exception as exc:
        traceback.print_exc()
        result = {"ok": False, "reason": f"The export stopped ({type(exc).__name__}: {exc})", "log": True}
    part = Path(job["result"] + ".part")
    part.write_text(json.dumps(result), encoding="utf-8")
    os.replace(part, job["result"])


# ---------------------------------------------------------------- in the window's Blender

_orphans: list = []          # (process, staging): Blenders stopped that a batch gave up waiting for


def _reap_orphans():
    """Remove the staging folder of each Blender a batch gave up waiting for, once it has ended; until then the
    folder stays in _in_use, which no sweep removes, and the Blender still ends with this one (the job object, its
    own watch). A timer of the window while one runs, and run by each batch."""
    for entry in list(_orphans):
        proc, staging = entry
        try:
            ended = proc.poll() is not None
        except Exception:
            ended = False
        if ended:
            _remove(staging)
            _orphans.remove(entry)
    return 5.0 if _orphans else None


def _adopt(proc, staging) -> None:
    _orphans.append((proc, staging))
    try:
        proc.kill()
    except OSError:
        pass
    if not bpy.app.background and not bpy.app.timers.is_registered(_reap_orphans):
        bpy.app.timers.register(_reap_orphans, first_interval=5.0, persistent=True)


def _remove(path) -> None:
    """Delete a folder of ours, waiting a little for a Blender just stopped to let go of its files."""
    if path is None:
        return
    _in_use.discard(str(path))
    for _ in range(10):
        shutil.rmtree(path, ignore_errors=True)
        if not Path(path).exists():
            return
        time.sleep(0.2)


def commit(staging: Path, final: Path) -> list[str]:
    """Move the files of `staging` into `final` (made if need be), in place of those of the same name, all or none: if
    one can't be moved (a file open in another program, say), those already moved go back, and `final` is as it was.
    Raises OSError then, or Stuck if an earlier file couldn't go back or a new one couldn't be taken out. A folder or
    a link where a file goes is never replaced (OSError, before anything moves). Returns the names of what `final`
    holds that `staging` didn't bring, or None if they couldn't be listed."""
    names = sorted(p.name for p in staging.iterdir() if p.is_file() and p.name != OWNER)
    for n in names:                   # only files are replaced: never a folder, or what a link leads to
        there = final / n
        if there.is_symlink() or (os.path.lexists(there) and not there.is_file()):
            raise OSError(f"{there} is a folder or a link, which the export won't replace")
    made = not final.exists()
    final.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=f"{STAGING}{BACKUP}{os.getpid()}_", dir=final.parent))
    old, new = [], []
    try:
        for n in names:
            if (final / n).exists():
                os.replace(final / n, backup / n)
                old.append(n)
        for n in names:
            os.replace(staging / n, final / n)
            new.append(n)
    except OSError as exc:
        left = []
        for n in reversed(new):
            try:
                os.replace(final / n, staging / n)
            except OSError:
                if n in old:
                    continue          # the earlier file of that name goes back over it below
                try:
                    os.remove(final / n)
                except OSError:
                    left.append(n)
        stuck = []
        for n in reversed(old):
            try:
                os.replace(backup / n, final / n)
            except OSError:
                stuck.append(n)
        if stuck or left:             # say what the folder holds now, and where the earlier files are
            parts = [f"the new {', '.join(left)} couldn't be taken out of {final}"] if left else []
            if stuck:
                parts.append(f"the earlier {', '.join(stuck)} couldn't go back, and are in {backup}")
            else:
                _remove(backup)
            raise Stuck(f"{exc}; {'; '.join(parts)}") from exc
        _remove(backup)
        if made:
            try:
                final.rmdir()
            except OSError:
                pass
        raise
    _remove(backup)
    brought = set(names)
    try:                              # the export is in place: what can't be listed now is only not named
        return sorted(p.name + ("/" if p.is_dir() else "") for p in final.iterdir() if p.name not in brought)
    except OSError:
        return None


@dataclass
class Job:
    path: str                 # the .blend file
    folder: str               # its character's folder, in the output folder
    status: str = "WAITING"
    message: str = ""


def _last_line(log: Path) -> str:
    try:
        lines = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return f": {lines[-1]}" if lines else ""


class Batch:
    """The files of a batch, exported one after the other by background Blenders. poll() moves it on without
    waiting; on_change(job) is called each time a job's status changes."""

    def __init__(self, jobs, out: Path, options: dict, on_change=None, binary: str = "", time_limit: float = 0.0):
        self.jobs = list(jobs)
        self.out = Path(out)
        self.options = dict(options)
        self.on_change = on_change
        self.binary = binary or bpy.app.binary_path
        self.time_limit = float(time_limit)                       # seconds a file may take; 0: no limit
        _reap_orphans()
        self.swept = sweep(self.out)                               # what crashed batches left
        self.stopping = []                                         # (process, staging, give up at, job) not ended
        self.work = _mkdtemp(WORK)                                 # each job's settings, result and output
        self.started = 0.0
        self.current = -1
        self.proc = None
        self.log = None
        self.staging = None
        self.cancelled = False
        self.keep_work = False                                   # a failure names a log kept in it
        for i in range(len(self.jobs)):
            self._set(i, "WAITING")

    def _set(self, i: int, status: str, message: str = "") -> None:
        job = self.jobs[i]
        job.status, job.message = status, message
        if self.on_change is not None:
            self.on_change(job)

    def progress(self) -> str:
        if 0 <= self.current < len(self.jobs):
            return f"Exporting {self.current + 1} of {len(self.jobs)}: {Path(self.jobs[self.current].path).name}"
        return f"Exporting {len(self.jobs)} files"

    def poll(self) -> bool:
        """Finish the export that ended, start the next. False once no file is left. While a Blender stopped hasn't
        ended, nothing else starts."""
        _reap_orphans()
        if self.proc is not None:
            if self.proc.poll() is None:
                if not self.time_limit or time.monotonic() - self.started < self.time_limit:
                    return True
                self._timed_out()
            else:
                self._finish()
        if self.stopping:                    # a Blender stopped (a cancel, the Time Limit) that hasn't ended yet
            self._reap()
            if self.stopping:
                return True
        while not self.cancelled and self.current + 1 < len(self.jobs):
            self.current += 1
            if self._start():
                return True
        self._close()
        return False

    def _timed_out(self) -> None:
        """The Blender exporting the file is still at it after the time limit: stop it, and the file fails."""
        i, job = self.current, self.jobs[self.current]
        self._end_process()
        self.keep_work = True
        log = self.work / f"{i}.log"
        limit = bpy.utils.units.to_string("NONE", "TIME", self.time_limit)
        self._set(i, "FAILED", f"Stopped: still exporting after {limit}, the Time Limit{_last_line(log)}. Its files "
                               f"weren't used, and {job.folder} was left as it was. Its output: {log}")
        _remove(self.staging)
        self.staging = None

    def _end_process(self) -> None:
        """Stop the Blender exporting a file, and close its output. One that hasn't ended after STOP_WAIT seconds
        goes to self.stopping, with its staging folder, which it may still write in: poll() waits for it, then
        removes that folder."""
        proc, self.proc = self.proc, None
        if self.log is not None:
            self.log.close()
            self.log = None
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=STOP_WAIT)
        except subprocess.TimeoutExpired:
            self.stopping.append((proc, self.staging, time.monotonic() + STOP_GIVE_UP, self.current))
            self.staging = None

    def _reap(self) -> None:
        """Remove the staging folder of each Blender stopped that has ended. One still running after STOP_GIVE_UP
        seconds no longer holds the batch: _orphans watches it until it ends, and its file says where it may still
        write."""
        for entry in list(self.stopping):
            proc, staging, give_up, i = entry
            if proc.poll() is not None:
                _remove(staging)
                self.stopping.remove(entry)
            elif time.monotonic() > give_up:
                self.stopping.remove(entry)
                _adopt(proc, staging)
                job = self.jobs[i]
                self._set(i, job.status, f"{job.message}\nIts Blender (process {proc.pid}) didn't stop: what it may "
                                         f"still write is in {staging}, which is removed once it ends (it ends with "
                                         f"this Blender at the latest)")

    def wait(self, step: float = 0.2) -> None:
        """Run the batch to its end (background mode, scripts)."""
        while self.poll():
            time.sleep(step)

    def _start(self) -> bool:
        i, job = self.current, self.jobs[self.current]
        blend = Path(job.path)
        if not blend.is_file():
            self._set(i, "FAILED", f"File not found: {blend}")
            return False
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            self.staging = _mkdtemp(STAGING, self.out)
        except OSError as exc:
            self._set(i, "FAILED", f"Can't write in {self.out} ({exc.strerror or exc})")
            return False
        spec = {"blend": str(blend), "staging": str(self.staging), "result": str(self.work / f"{i}.json"),
                "addon": ADDON_DIR.name, "addon_parent": str(ADDON_DIR.parent), "options": self.options,
                "parent": os.getpid()}
        job_file = self.work / f"{i}_job.json"
        try:
            job_file.write_text(json.dumps(spec), encoding="utf-8")
            self.log = open(self.work / f"{i}.log", "wb")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | (BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
            self.proc = subprocess.Popen(command(self.binary, job_file), stdin=subprocess.DEVNULL, stdout=self.log,
                                         stderr=subprocess.STDOUT, creationflags=flags)
            self.started = time.monotonic()
            _tie(self.proc)
        except OSError as exc:
            if self.log is not None:
                self.log.close()
                self.log = None
            _remove(self.staging)
            self.staging = None
            self._set(i, "FAILED", f"Can't start the Blender that exports it ({self.binary}: {exc})")
            return False
        self._set(i, "RUNNING")
        return True

    def _finish(self) -> None:
        i, job = self.current, self.jobs[self.current]
        code = self.proc.returncode
        self.proc = None
        self.log.close()
        self.log = None
        log = self.work / f"{i}.log"
        try:
            result = json.loads((self.work / f"{i}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None
        try:
            if result is None:
                self.keep_work = True
                self._set(i, "FAILED", f"Blender stopped before the export ended (exit code {code}){_last_line(log)}. "
                                       f"Its output: {log}")
            elif code != 0:            # only a Blender that ended well gives files to use
                self.keep_work = True
                self._set(i, "FAILED", f"Blender ended with exit code {code} after the export{_last_line(log)}: its "
                                       f"files weren't used, and {job.folder} was left as it was. Its output: {log}")
            elif not result.get("ok"):
                reason = result.get("reason") or "The export failed"
                if result.get("log"):
                    self.keep_work = True
                    reason += f". Its output: {log}"
                self._set(i, "FAILED", reason)
            elif not result.get("files"):  # what was asked has nothing to write for this character
                why = "; ".join(result.get("warnings", [])) or "nothing to write"
                self._set(i, "FAILED", f"{result.get('armature', '')}: nothing was written ({why}), and "
                                       f"{job.folder} was left as it was")
            else:
                final = self.out / job.folder
                moved = destination_problem(self.out, job.folder) or self._shared(i)
                try:
                    there = {p.name for p in self.staging.iterdir() if p.is_file() and p.name != OWNER}
                    missing = [n for n in result.get("files", []) if n not in there]
                    if missing:
                        raise OSError(f"{', '.join(missing)} wasn't written")
                    if moved:          # made a link since the batch started
                        raise OSError(moved)
                    extra = commit(self.staging, final)
                except Stuck as exc:
                    self._set(i, "FAILED", f"Can't put the files in {final} ({exc})")
                except OSError as exc:
                    self._set(i, "FAILED", f"Can't put the files in {final} ({exc}): it was left as it was")
                else:
                    lines = [f"{result.get('armature', '')}: wrote {', '.join(result.get('written', []))} to {final}"]
                    warnings = list(result.get("warnings", []))
                    if extra is None:
                        warnings.append(f"Couldn't list what else {job.folder} holds: if it holds files of an earlier "
                                        f"export, don't use them with this one")
                    elif extra:
                        warnings.append(f"{job.folder} also holds what this export didn't write: {', '.join(extra)}. "
                                        f"If they are from an earlier export, don't use them with this one")
                    self._set(i, "WARNINGS" if warnings else "DONE", "\n".join(lines + warnings))
        finally:
            _remove(self.staging)
            self.staging = None

    def _shared(self, i: int) -> str:
        """Why job i's folder isn't its own any more (a link or a junction made since the batch started leads it to
        another job's folder), or ""."""
        here = _real(self.out / self.jobs[i].folder)
        others = [Path(j.path).name for k, j in enumerate(self.jobs)
                  if k != i and _real(self.out / j.folder.strip()) == here]
        return f"{self.out / self.jobs[i].folder} leads to the folder of {', '.join(others)}" if others else ""

    def cancel(self) -> None:
        """Stop the export running, whose character's folder is left as it was, and those still waiting."""
        self.cancelled = True
        self._end_process()
        _remove(self.staging)
        self.staging = None
        if 0 <= self.current < len(self.jobs) and self.jobs[self.current].status in ("WAITING", "RUNNING"):
            job = self.jobs[self.current]
            self._set(self.current, "CANCELLED", f"Cancelled while it was exported: {job.folder} was left as it was")
        for i in range(self.current + 1, len(self.jobs)):
            if self.jobs[i].status == "WAITING":
                self._set(i, "CANCELLED", "Not exported: the batch was cancelled")

    def abort(self) -> None:
        """Cancel, and clean up at once: the batch won't be polled again (an error, Blender quitting). If telling a
        status fails, the rest goes on without telling."""
        try:
            try:
                self.cancel()
            except Exception:
                traceback.print_exc()
                self.on_change = None
                self.cancel()
        finally:
            self._close()

    def _close(self) -> None:
        for proc, staging, _give_up, _i in self.stopping:            # stopped by abort: still watched
            _adopt(proc, staging)
        self.stopping = []
        if not self.keep_work:
            _remove(self.work)
        else:                         # its logs stay, until a batch started after this Blender ends (sweep)
            _in_use.discard(str(self.work))


def plan(context) -> tuple[list, Path, dict]:
    """The jobs, the output folder and the export settings of the list, or Refused: why the batch can't start."""
    st = settings(context)
    if not len(st.files):
        raise Refused("Add .blend files to the list first")
    if not (st.dna or st.character or st.animation):
        raise Refused("Nothing to write: turn on DNA Files, Character FBX or Face Animation Curves")
    raw = st.directory.strip()
    if not raw:
        raise Refused("Choose the output folder")
    if raw.startswith("//"):
        raise Refused(f"The output folder {raw} is relative to a file (it was set while the open file wasn't saved): "
                      f"the settings are kept for every file, so choose a full path")
    out = Path(bpy.path.abspath(raw))
    if not out.is_absolute():
        raise Refused(f"The output folder {raw} is relative to the open file, which isn't saved: choose a full path")
    if out.exists() and not out.is_dir():
        raise Refused(f"The output folder {out} is a file")
    if st.animation and st.same_frames and st.frame_end < st.frame_start:
        raise Refused(f"End frame {st.frame_end} is before Start frame {st.frame_start}: nothing was exported")
    bad = [f"{Path(f.path).name} ({why})" for f in st.files if (why := folder_problem(f.folder))]
    if bad:
        raise Refused(f"Give each file a folder name it can have: {'; '.join(bad)}. Nothing was exported")
    shared = clashes(st)
    if shared:
        names = "; ".join(" and ".join(v) for v in shared.values())
        raise Refused(f"Files would write to the same folder ({names}): give each file its own. Nothing was exported")
    leads = [why for f in st.files if (why := destination_problem(out, f.folder.strip()))]
    if leads:
        raise Refused(f"A folder of the list can't be the character's own ({'; '.join(leads)}): give the file another "
                      f"folder, or move what is in the way. Nothing was exported")
    by = {}
    for f in st.files:                # two names can lead to one folder through a link or a junction
        by.setdefault(_real(out / f.folder.strip()), []).append(Path(f.path).name)
    shared = [" and ".join(v) for v in by.values() if len(v) > 1]
    if shared:
        raise Refused(f"Files would write to the same folder ({'; '.join(shared)}), through a link or a junction: "
                      f"give each file its own. Nothing was exported")
    jobs = [Job(str(Path(bpy.path.abspath(f.path))), f.folder.strip()) for f in st.files]
    options = {"dna": st.dna, "character": st.character, "animation": st.animation, "skeleton": st.skeleton,
               "lod_files": st.lod_files,
               "frame_start": st.frame_start if st.same_frames else -1,
               "frame_end": st.frame_end if st.same_frames else -1}
    return jobs, out, options


def unsaved_in_list(context) -> str:
    """The open file's name when it is in the list with changes not saved, else ""."""
    if not bpy.data.filepath or not bpy.data.is_dirty:
        return ""
    here = bpy.data.filepath
    return Path(here).name if any(_same_file(f.path, here) for f in settings(context).files) else ""


_active: Batch | None = None


def active() -> Batch | None:
    """The batch running, if any."""
    return _active


def _store(job: Job) -> None:
    """Show a job's status in the list."""
    try:
        st = settings()
    except AttributeError:        # no window manager to hold it any more
        return
    key = _key(job.path)
    for f in st.files:
        if _key(f.path) == key:
            f.status, f.message = job.status, job.message
    _touch()
    redraw_3d_views()


def _tick():
    global _active
    batch = _active
    if batch is None:
        return None
    try:
        if batch.poll():
            return 0.25
    except Exception:
        traceback.print_exc()
        try:
            batch.abort()
        except Exception:
            traceback.print_exc()
    _active = None
    redraw_3d_views()
    return None


def _stop(quitting: bool = False) -> None:
    """Stop the batch running: the add-on is unregistered, or Blender quits (when nothing of Blender's data is left
    to show it in)."""
    global _active
    batch, _active = _active, None
    if batch is not None:
        if quitting:
            batch.on_change = None
        batch.abort()


atexit.register(_stop, True)


def shown_status(item) -> str:
    """The status a file of the list shows: one left waiting or running by a batch that no longer runs (Blender quit
    in the middle) is shown as not exported."""
    if item.status in ("WAITING", "RUNNING") and _active is None:
        return "NONE"
    return item.status


def summary(st) -> str:
    counts = {}
    for f in st.files:
        s = shown_status(f)
        counts[s] = counts.get(s, 0) + 1
    order = ("DONE", "WARNINGS", "FAILED", "CANCELLED")
    return ", ".join(f"{counts[s]} {_LABELS[s].lower()}" for s in order if counts.get(s))


# ---------------------------------------------------------------- operators

class MFB_OT_batch_add_files(bpy.types.Operator):
    """Add .blend files to the list"""
    bl_idname = "mfb.batch_add_files"
    bl_label = "Add Files"
    bl_options = {"INTERNAL"}

    directory: StringProperty(subtype="DIR_PATH")
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    filter_glob: StringProperty(default="*.blend", options={"HIDDEN"})
    filter_blender: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _active is None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        folder = Path(bpy.path.abspath(self.directory))
        added, known = add_files(context, [folder / f.name for f in self.files if f.name])
        self.report({"INFO"}, f"Added {added} file{'s' if added != 1 else ''}"
                    + (f", {known} already in the list" if known else ""))
        return {"FINISHED"}


class MFB_OT_batch_add_folder(bpy.types.Operator):
    """Add every .blend file of a folder to the list (not those of its sub-folders)"""
    bl_idname = "mfb.batch_add_folder"
    bl_label = "Add Folder"
    bl_options = {"INTERNAL"}

    directory: StringProperty(subtype="DIR_PATH")
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _active is None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        folder = Path(bpy.path.abspath(self.directory))
        if not folder.is_dir():
            self.report({"ERROR"}, f"No folder {folder}")
            return {"CANCELLED"}
        found = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".blend"),
                       key=lambda p: p.name.casefold())
        if not found:
            self.report({"WARNING"}, f"No .blend file in {folder}")
            return {"CANCELLED"}
        added, known = add_files(context, found)
        self.report({"INFO"}, f"Added {added} file{'s' if added != 1 else ''}"
                    + (f", {known} already in the list" if known else ""))
        return {"FINISHED"}


class MFB_OT_batch_remove(bpy.types.Operator):
    """Take the selected file out of the list (the file and its exports stay where they are)"""
    bl_idname = "mfb.batch_remove"
    bl_label = "Remove File"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        st = settings(context)
        return _active is None and 0 <= st.index < len(st.files)

    def execute(self, context):
        st = settings(context)
        st.files.remove(st.index)
        st.index = min(st.index, len(st.files) - 1)
        _touch()
        return {"FINISHED"}


class MFB_OT_batch_clear(bpy.types.Operator):
    """Empty the list (the files and their exports stay where they are)"""
    bl_idname = "mfb.batch_clear"
    bl_label = "Clear List"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _active is None and len(settings(context).files) > 0

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        st = settings(context)
        st.files.clear()
        st.index = 0
        _touch()
        return {"FINISHED"}


class MFB_OT_batch_export(bpy.types.Operator):
    """Export the character of each file of the list into its folder, one file after the other, each in a Blender of
    its own started in the background. The open file is left as it is"""
    bl_idname = "mfb.batch_export"
    bl_label = "Export All"
    bl_options = {"INTERNAL"}

    save_open: BoolProperty(
        name="Save the Open File", options={"SKIP_SAVE"},
        description="Save the open file first, when it is in the list with unsaved changes")

    @classmethod
    def poll(cls, context):
        return _active is None

    def invoke(self, context, event):
        try:
            plan(context)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        unsaved = unsaved_in_list(context)
        if unsaved and not self.save_open:
            self.save_open = True
            return context.window_manager.invoke_confirm(
                self, event, title="Save Before Batch Export", icon="WARNING", confirm_text="Save and Export All",
                message=f"{unsaved} has unsaved changes. The batch exports each file as it is saved: save it first?")
        return self.execute(context)

    def execute(self, context):
        global _active
        if _active is not None:
            self.report({"ERROR"}, "A batch export is already running")
            return {"CANCELLED"}
        try:
            jobs, out, options = plan(context)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        unsaved = unsaved_in_list(context)
        if unsaved:
            if not self.save_open:
                self.report({"ERROR"}, f"{unsaved} has unsaved changes: save it first, as the batch exports each file "
                                       f"as it is saved")
                return {"CANCELLED"}
            try:
                saved = bpy.ops.wm.save_mainfile()
            except RuntimeError as exc:
                saved = str(exc)
            if saved != {"FINISHED"}:
                self.report({"ERROR"}, f"{unsaved} couldn't be saved, so nothing was exported ({saved})")
                return {"CANCELLED"}
        _active = Batch(jobs, out, options, on_change=_store, time_limit=settings(context).time_limit)
        if bpy.app.background:       # no event loop to run a timer: the whole batch, now
            batch = _active
            try:
                batch.wait()
            except Exception:
                traceback.print_exc()
                batch.abort()
            finally:
                _active = None
            done = summary(settings(context)) or "nothing exported"
            exported = sum(j.status in ("DONE", "WARNINGS") for j in batch.jobs)
            if not exported:         # a script sees the batch fail, as an export refused
                self.report({"ERROR"}, f"Batch Export: no file was exported ({done})")
                return {"CANCELLED"}
            self.report({"WARNING"} if exported < len(batch.jobs) else {"INFO"}, f"Batch Export: {done}")
            return {"FINISHED"}
        bpy.app.timers.register(_tick, first_interval=0.1, persistent=True)
        self.report({"INFO"}, f"Exporting {len(jobs)} file{'s' if len(jobs) != 1 else ''} to {out}")
        return {"FINISHED"}


class MFB_OT_batch_cancel(bpy.types.Operator):
    """Stop the file being exported, whose character's folder is left as it was, and those still waiting. The files
    already exported are kept"""
    bl_idname = "mfb.batch_cancel"
    bl_label = "Cancel"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _active is not None

    def execute(self, context):
        _active.cancel()
        self.report({"INFO"}, "Batch Export cancelled")
        return {"FINISHED"}


# ---------------------------------------------------------------- panel

def _wrapped(layout, text: str, context, icon: str = "NONE") -> None:
    """Labels for a text too long for one line of the sidebar."""
    width = context.region.width if context.region is not None else 300
    chars = max(24, int(width / (7 * context.preferences.system.ui_scale)))
    for k, line in enumerate(textwrap.wrap(text, chars) or [""]):
        layout.label(text=line, icon=icon if k == 0 else ("BLANK1" if icon != "NONE" else "NONE"))


class MFB_UL_batch_files(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.label(text=Path(item.path).name, icon=_ICONS[shown_status(item)])
        sub = row.row(align=True)
        folder = os.path.normcase(item.folder.strip()).casefold()
        sub.alert = bool(folder_problem(item.folder)) or folder in clashes(data)
        sub.enabled = _active is None
        sub.prop(item, "folder", text="", emboss=True)


class MFB_PT_batch_export(bpy.types.Panel):
    bl_label = "Batch Export"
    bl_idname = "MFB_PT_batch_export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_parent_id = "MFB_PT_export"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        st = settings(context)
        idle = _active is None
        layout.label(text="Exports each file's character into a")
        layout.label(text="folder of its own, named in the list.")
        row = layout.row()
        row.template_list("MFB_UL_batch_files", "", st, "files", st, "index", rows=4)
        col = row.column(align=True)
        col.operator("mfb.batch_add_files", text="", icon="ADD")
        col.operator("mfb.batch_add_folder", text="", icon="FILE_FOLDER")
        col.operator("mfb.batch_remove", text="", icon="REMOVE")
        col.separator()
        col.operator("mfb.batch_clear", text="", icon="TRASH")
        if 0 <= st.index < len(st.files):
            item = st.files[st.index]
            box = layout.box()
            _wrapped(box, item.path, context, icon="FILE_BLEND")
            status = shown_status(item)
            box.label(text=_LABELS[status], icon=_ICONS[status])
            if status != "NONE":
                for line in item.message.splitlines():
                    _wrapped(box, line, context)
        col = layout.column()
        col.enabled = idle
        col.prop(st, "directory")
        col.prop(st, "dna")
        col.prop(st, "character")
        sub = col.column()
        sub.active = st.character
        sub.prop(st, "skeleton")
        sub.prop(st, "lod_files")
        col.prop(st, "animation")
        sub = col.column()
        sub.active = st.animation
        sub.prop(st, "same_frames")
        row = sub.row(align=True)
        row.active = st.same_frames
        row.prop(st, "frame_start")
        row.prop(st, "frame_end")
        col.prop(st, "time_limit")
        if idle:
            layout.operator("mfb.batch_export", icon="EXPORT")
            done = summary(st)
            if done:
                layout.label(text=f"Last export: {done}")
        else:
            layout.label(text=_active.progress(), icon="SORTTIME")
            layout.operator("mfb.batch_cancel", icon="CANCEL")


# MFB_PG_batch_file and MFB_PG_batch are registered by menu.py, before the preferences that hold them.
CLASSES = (MFB_OT_batch_add_files, MFB_OT_batch_add_folder, MFB_OT_batch_remove, MFB_OT_batch_clear,
           MFB_OT_batch_export, MFB_OT_batch_cancel, MFB_UL_batch_files, MFB_PT_batch_export)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mfb_batch = bpy.props.PointerProperty(type=MFB_PG_batch)


def unregister():
    _stop()
    for timer in (_tick, _reap_orphans):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    del bpy.types.WindowManager.mfb_batch
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

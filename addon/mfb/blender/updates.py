"""Check for Updates, the daily check and the update notice.

Each release publishes an `index.json`, made by `blender --command extension server-generate` from the release
zip: its `mfb` entry gives the version, the Blender version it needs, and the zip's name (relative to that release's
download folder), size and sha256. The add-on reads it from one fixed URL (a release download, not the GitHub REST
API, whose anonymous calls are limited per IP).

No request is made in the background or unless Blender's Allow Online Access is on (`bpy.app.online_access`).
Requests run on a thread with a short timeout; a timer hands each result back to Blender's main thread.

When a newer version that this Blender can run is found, a notice opens: Install Now downloads the zip from the
versioned release and checks its size and hash, then a second notice offers Blender's own Install from Disk
operator (`extensions.package_install_files`, run straight from its button: it disables the add-on, replaces its
files and enables it again, so the add-on never runs it from one of its own operators). That works for a copy
installed as an extension in a repository Blender installs into; any other copy is pointed to the release page.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import bpy

from . import game_lod, menu, rig

RELEASES = "https://github.com/Mesh-Wrights/MetaHumanForBlender/releases"
INDEX_URL = f"{RELEASES}/latest/download/index.json"
DOWNLOAD = RELEASES + "/download/v{version}/"       # a release's own files: where the index's archive_url points
TIMEOUT = 10.0                                       # seconds, per request
DAY = 24 * 3600.0
STARTUP_DELAY = 10.0                                 # seconds after the add-on registers before the first daily look
DAILY_TICK = 3600.0                                  # then how often it looks again whether a check is due
POLL = 0.25                                          # while a request runs
PENDING_POLL = 2.0                                   # while a notice waits for a window
PACKAGE_ID = "mfb"
ZIP_NAME = re.compile(r"MetaHuman-for-Blender-(\d+(?:\.\d+)*)\.zip")
BUSY_JOBS = (("OBJECT_BAKE", "a bake"), ("RENDER", "a render"))

state: dict = {}
_results: queue.Queue = queue.Queue()
_job_running = bpy.app.is_job_running
_checked_at: list = [None]                           # the last check this session (if the stamp can't be written)


def _reset() -> None:
    """Forget every result. A thread still running then reports to a generation no one reads."""
    gen = state.get("gen", 0) + 1
    state.clear()
    state.update(gen=gen, checking=False, downloading=False, auto=False, result=None, error=None, staged=None,
                 pending=None)


_reset()


# --------------------------------------------------------------------------- pure parts


def version_tuple(v: str) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in str(v).split("."))


def parse_index(data, current: str, blender: tuple) -> dict:
    """What the release index says against the installed version and this Blender: {"status": "newer" (can be
    installed here), "needs_blender" (newer, needs a newer Blender) or "current", "version", "blender_min",
    "archive_url", "size", "hash"}. Raises ValueError when the index isn't one, or its entry lacks a field."""
    entries = data.get("data") if isinstance(data, dict) else None
    entry = next((e for e in entries if isinstance(e, dict) and e.get("id") == PACKAGE_ID), None) \
        if isinstance(entries, list) else None
    if entry is None:
        raise ValueError("the release index has no MetaHuman for Blender entry")
    version, need = entry.get("version"), entry.get("blender_version_min")
    url, size, digest = entry.get("archive_url"), entry.get("archive_size"), entry.get("archive_hash")
    for name, value in (("version", version), ("blender_version_min", need)):
        if not isinstance(value, str) or not re.fullmatch(r"\d+(\.\d+)*", value):
            raise ValueError(f"the release index gives no valid {name} ({value!r})")
    if not isinstance(url, str) or not url:
        raise ValueError("the release index gives no archive_url")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"the release index gives no valid archive_size ({size!r})")
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
        raise ValueError(f"the release index gives no sha256 archive_hash ({digest!r})")
    if version_tuple(version) <= version_tuple(current):
        status = "current"
    elif version_tuple(need) > tuple(blender)[:3]:
        status = "needs_blender"
    else:
        status = "newer"
    return {"status": status, "version": version, "blender_min": need, "archive_url": url, "size": size,
            "hash": digest.lower()}


def archive_url(result: dict, download: str | None = None) -> str:
    """The zip's URL: the index's archive_url, resolved against that version's release folder, which it must stay
    in (an index can't send the download anywhere else)."""
    base = (download or DOWNLOAD).format(version=result["version"])
    url = urllib.parse.urljoin(base, result["archive_url"])
    if not result["archive_url"] or not url.startswith(base) or url == base:
        raise ValueError(f"the release index points the download outside the release: {result['archive_url']!r}")
    return url


def verify(path: Path, size: int, digest: str) -> str | None:
    """Why the downloaded file isn't the one the index describes, or None."""
    algo, _, want = digest.partition(":")
    if algo != "sha256" or not want:
        return f"the release index gives no sha256 for the zip ({digest!r})"
    got = path.stat().st_size
    if got != size:
        return f"the download has {got} bytes, the release index says {size}"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != want.lower():
        return "the download doesn't match the release index's hash"
    return None


def due(last: float | None, now: float) -> bool:
    """Whether the daily check is due: never checked, a day or more ago, or the clock went back."""
    return last is None or now - last >= DAY or now < last


def same_release(a: dict | None, b: dict | None) -> bool:
    return bool(a) and bool(b) and a["version"] == b["version"] and a["hash"] == b["hash"]


# --------------------------------------------------------------------------- requests (threads)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "MetaHuman-for-Blender"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read()


def check_worker(gen: int, index_url: str, current: str, blender: tuple, out: queue.Queue) -> None:
    try:
        out.put((gen, "check", parse_index(json.loads(_get(index_url).decode("utf-8")), current, blender), None))
    except Exception as exc:
        out.put((gen, "check", None, f"Could not check for updates: {exc}"))


def download_worker(gen: int, result: dict, download: str | None, root: Path, out: queue.Queue) -> None:
    """Download the release zip into a new folder under root and check it. Reports {"path", "version", "hash"}."""
    folder = None
    try:
        url = archive_url(result, download)
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="update_", dir=root))
        path = folder / f"MetaHuman-for-Blender-{result['version']}.zip"
        path.write_bytes(_get(url))
        why = verify(path, result["size"], result["hash"])
        if why:
            raise ValueError(why)
        out.put((gen, "download", {"path": str(path), "version": result["version"], "hash": result["hash"]}, None))
    except Exception as exc:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        out.put((gen, "download", None, f"Could not download the update: {exc}"))


# --------------------------------------------------------------------------- main thread


def blocked(background: bool | None = None, online: bool | None = None) -> str | None:
    """Why no request may be made now (Blender's own state unless given), or None."""
    if bpy.app.background if background is None else background:
        return "Blender runs in the background"
    if not (bpy.app.online_access if online is None else online):
        return "Online access is off (Preferences > System > Network)"
    return None


def extension_repo() -> str | None:
    """The extension repository the add-on is installed in ("user_default"...), or None for any other install."""
    parts = menu.PACKAGE.split(".")
    return parts[1] if len(parts) == 3 and parts[0] == "bl_ext" else None


def _repo(module: str | None):
    return next((r for r in bpy.context.preferences.extensions.repos if r.module == module), None) if module else None


def install_repo() -> tuple[str | None, str]:
    """(the repository Install from Disk can put the update into, or None; why not). The rule is Blender's own for
    that operator's repositories (bl_pkg: repo_iter_valid_only with exclude_system, and repo_paths_or_none)."""
    module = extension_repo()
    if module is None:
        return None, "This copy wasn't installed as an extension"
    repo = _repo(module)
    if repo is None or not repo.enabled:
        return None, f"Its extension repository ({module}) isn't enabled"
    if not repo.use_remote_url and repo.source == "SYSTEM":
        return None, f"It is in Blender's system repository ({repo.name}), which Blender doesn't install into"
    if not repo.directory or (repo.use_remote_url and not repo.remote_url):
        return None, f"Its extension repository ({repo.name}) has no directory or no URL set"
    return module, ""


def lock_reason(directory: str) -> str | None:
    """Why Blender would refuse to lock this repository now, or None. Blender's installer disables the add-on before
    it takes the lock, and doesn't enable it again when that fails (bl_extension_ops, package_install_files), so
    Install waits for the lock. A lock whose owner (a path) is gone is stale: Blender removes it and goes on."""
    lock = Path(directory) / ".blender_ext" / "index.lock"
    if not lock.exists():
        return None
    try:
        with open(lock, "r", encoding="utf8") as f:
            owner = f.read(16384)
    except (OSError, UnicodeError) as exc:
        return f"Blender can't read the extension repository's lock ({exc})"
    if owner and os.path.exists(owner):
        return "Blender is busy with the extension repository (here or in another Blender): try again in a moment"
    return None


_writable: dict = {}                                 # directory: (time, reason), so a redraw doesn't write each time


def write_reason(directory: str, now: float | None = None) -> str | None:
    """Why Blender couldn't write its lock in this repository (read-only, a file in the way...), or None. Blender's
    installer would then disable the add-on and stop (see lock_reason). Tried by writing a file where the lock goes,
    as Blender does (it makes the .blender_ext folder too), always the same file, so a file that can't be removed
    is overwritten rather than added to; the answer is kept a few seconds (by the monotonic clock)."""
    now = time.monotonic() if now is None else now
    cached = _writable.get(directory)
    if cached and now - cached[0] < 5.0:
        return cached[1]
    private = Path(directory) / ".blender_ext"
    try:
        private.mkdir(parents=True, exist_ok=True)
        probe = private / "mfb_write_test.tmp"
        probe.write_bytes(b"")
        probe.unlink()
        why = None
    except OSError as exc:
        why = f"Blender can't write to the extension repository ({exc})"
    _writable[directory] = (now, why)
    return why


def busy_reason() -> str | None:
    """Why installing now would lose work in progress or fail, or None."""
    repo = _repo(install_repo()[0])
    if repo is not None and (why := lock_reason(repo.directory) or write_reason(repo.directory)):
        return why
    for job, what in BUSY_JOBS:
        try:
            if _job_running(job):
                return f"Wait for {what} to finish"
        except (TypeError, ValueError):
            pass
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue
        if obj.get(rig.PROP_EDITING):
            return f"Finish editing the pose of {obj.name} in the Pose Editor first"
        if game_lod.previewing(obj):
            return f"End the Game LOD preview of {obj.name} first"
    return None


def _absolute(path) -> Path | None:
    """A folder path Blender gave, if it is one: Blender returns "" when it can't make the folder."""
    return Path(path) if isinstance(path, str) and path and os.path.isabs(path) else None


def _stamp_path() -> Path | None:
    """Where the time of the last check is kept: the add-on's own extension folder, or Blender's config folder."""
    try:
        base = _absolute(bpy.utils.extension_path_user(menu.PACKAGE, path="", create=True))
    except Exception:
        base = None
    if base is None:
        base = _absolute(bpy.utils.user_resource("CONFIG", path="mfb", create=True))
    return base / "update_check.json" if base else None


def _downloads_root() -> Path:
    """This Blender session's own folder for downloads: in Blender's session temp folder, which outlives the add-on
    (Blender's installer reads the zip after unregistering it) and which Blender deletes when it quits. No other
    session looks in it."""
    base = _absolute(bpy.app.tempdir) or Path(tempfile.gettempdir())
    return base / f"mfb_updates_{os.getpid()}"     # Blender falls back to the shared temp folder if it must


def prune_downloads(root: Path, current: str) -> None:
    """In this session's folder, remove the downloads of this version or an older one (installed, or superseded):
    a folder that holds such a zip and nothing else."""
    if not root.is_dir():
        return
    for folder in root.glob("update_*"):
        try:
            entries = list(folder.iterdir()) if folder.is_dir() and not folder.is_symlink() else []
        except OSError:
            continue
        if len(entries) != 1:
            continue
        zip_file = entries[0]
        found = ZIP_NAME.fullmatch(zip_file.name)
        if not found or zip_file.is_symlink() or not zip_file.is_file():
            continue
        if version_tuple(found.group(1)) <= version_tuple(current):
            try:
                zip_file.unlink()
                folder.rmdir()                             # fails, and keeps it, if something was added meanwhile
            except OSError:
                pass


def _drop_staged() -> None:
    staged = state["staged"]
    state["staged"] = None
    if staged:
        shutil.rmtree(Path(staged["path"]).parent, ignore_errors=True)


def last_check() -> float | None:
    path = _stamp_path()
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["time"]) if path else None
    except Exception:
        return None


def _stamp(now: float) -> None:
    _checked_at[0] = now
    path = _stamp_path()
    if path is not None:
        try:
            path.write_text(json.dumps({"time": now}), encoding="utf-8")
        except OSError:
            pass


def start_check(auto: bool, index_url: str | None = None) -> str | None:
    """Start a check on a thread (the result comes back through the timer). Why it didn't start, or None."""
    why = blocked()
    if why:
        return why
    if state["checking"]:
        _poll_soon()
        return "Already checking for updates"
    state.update(checking=True, auto=auto, error=None)
    threading.Thread(target=check_worker, daemon=True,
                     args=(state["gen"], index_url or INDEX_URL, menu.addon_version(), tuple(bpy.app.version),
                           _results)).start()
    _poll_soon()
    return None


def start_download(download: str | None = None, root: Path | None = None) -> str | None:
    """Start downloading the release found. Why it didn't start, or None."""
    why = blocked()
    if why:
        return why
    result = state["result"]
    if not result or result["status"] != "newer":
        return "No update to download"
    if state["downloading"]:
        _poll_soon()
        return "Already downloading the update"
    state.update(downloading=True, error=None)
    threading.Thread(target=download_worker, daemon=True,
                     args=(state["gen"], dict(result), download, root or _downloads_root(), _results)).start()
    _poll_soon()
    return None


def _poll_soon() -> None:
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=POLL, persistent=True)


def poll():
    """Timer: take the threads' results on Blender's main thread, and open the notice they call for."""
    while True:
        try:
            gen, kind, value, error = _results.get_nowait()
        except queue.Empty:
            break
        if gen != state["gen"]:
            if kind == "download" and value:
                shutil.rmtree(Path(value["path"]).parent, ignore_errors=True)
            continue
        if kind == "check":
            state.update(checking=False, error=error)
            _stamp(time.time())
            if value is not None:
                state["result"] = value
                if not same_release(state["staged"], value):
                    _drop_staged()
            if value is not None and value["status"] != "current":
                _deliver("update_notice")
            elif not state["auto"]:
                _message(error or f"MetaHuman for Blender {menu.addon_version()} is up to date",
                         "ERROR" if error else "CHECKMARK")
        else:
            state.update(downloading=False, error=error)
            if value and not same_release(value, state["result"]):
                shutil.rmtree(Path(value["path"]).parent, ignore_errors=True)    # the release changed meanwhile
            elif value:
                if state["staged"] and state["staged"]["path"] != value["path"]:
                    _drop_staged()
                state["staged"] = value
                _deliver("update_install")
            else:
                _message(error, "ERROR")
    if state["pending"]:
        _deliver(state["pending"])
    if state["checking"] or state["downloading"]:
        return POLL
    return PENDING_POLL if state["pending"] else None


def _window():
    wm = bpy.context.window_manager
    return bpy.context.window or (wm.windows[0] if wm and len(wm.windows) else None)


def _open(name: str) -> bool:
    win = _window()
    if win is None or win.screen is None:
        return False
    with bpy.context.temp_override(window=win, screen=win.screen):
        getattr(bpy.ops.mfb, name)("INVOKE_DEFAULT")
    return True


def _wanted(name: str) -> bool:
    """Whether a notice still has something to show: the update can go stale while it waits for a window."""
    if name == "update_install":
        return staged_ready()
    return bool(state["result"]) and state["result"]["status"] != "current"


def _deliver(name: str) -> None:
    """Open a notice now, or as soon as there is a window to open it in, unless it has nothing to show any more."""
    state["pending"] = None if not _wanted(name) or _open(name) else name


def _message(text: str, icon: str) -> None:
    win = _window()
    if win is None:
        print(f"[mfb] {text}")
        return

    def draw(self, _context):
        self.layout.label(text=text)

    with bpy.context.temp_override(window=win, screen=win.screen):
        bpy.context.window_manager.popup_menu(draw, title="MetaHuman for Blender", icon=icon)


def _daily_enabled() -> bool:
    prefs = menu._prefs()
    return prefs is not None and prefs.check_daily


def daily_tick(now: float) -> bool:
    """Start the daily check when it is on, allowed and due. Whether it started one."""
    # The saved time counts when it is later than this session's check (another Blender checked since) and not in
    # the future (saved before the clock went back, and maybe unwritable since).
    disk, mine = last_check(), _checked_at[0]
    last = disk if mine is None or (disk is not None and mine < disk <= now) else mine
    if not _daily_enabled() or blocked() is not None or state["checking"] or not due(last, now):
        return False
    return start_check(auto=True) is None


def _daily():
    """Timer for as long as the add-on is enabled: looks every hour whether the daily check is due."""
    daily_tick(time.time())
    return DAILY_TICK


# --------------------------------------------------------------------------- operators


class MFB_OT_check_updates(bpy.types.Operator):
    """Look for a newer version of the add-on (needs Allow Online Access in Preferences > System)"""
    bl_idname = "mfb.check_updates"
    bl_label = "Check for Updates"

    def execute(self, context):
        why = start_check(auto=False)
        if why:
            self.report({"WARNING"}, f"{why}. Nothing was checked")
            return {"CANCELLED"}
        self.report({"INFO"}, "Checking for updates...")
        return {"FINISHED"}


def notice_lines(result: dict, current: str, repo: str | None, why: str = "") -> list[str]:
    lines = [f"MetaHuman for Blender {result['version']} is available (you have {current})."]
    if result["status"] == "needs_blender":
        lines.append(f"It needs Blender {result['blender_min']} or later: this is {bpy.app.version_string}.")
    elif repo is None:
        lines.append(f"{why or 'This copy cannot be updated here'}: "
                     "download the new version from the release page.")
    else:
        lines.append("Install Now downloads it and checks it, then asks before installing.")
    return lines


def installable(result) -> bool:
    return bool(result) and result["status"] == "newer" and install_repo()[0] is not None


class MFB_OT_update_notice(bpy.types.Operator):
    """A newer version of MetaHuman for Blender is available"""
    bl_idname = "mfb.update_notice"
    bl_label = "Update Available"

    @classmethod
    def poll(cls, context):
        return bool(state["result"]) and state["result"]["status"] != "current"

    def invoke(self, context, event):
        ok = installable(state["result"])
        return context.window_manager.invoke_props_dialog(
            self, width=460, title="MetaHuman for Blender Update",
            confirm_text="Install Now" if ok else "Open Release Page")

    def draw(self, context):
        col = self.layout.column()
        repo, why = install_repo()
        for line in notice_lines(state["result"], menu.addon_version(), repo, why):
            col.label(text=line)
        if installable(state["result"]):
            col.operator("wm.url_open", text="Release Notes", icon="URL").url = f"{RELEASES}/latest"

    def execute(self, context):
        if not installable(state["result"]):
            bpy.ops.wm.url_open(url=f"{RELEASES}/latest")
            return {"FINISHED"}
        why = start_download()
        if why:
            self.report({"WARNING"}, why)
            return {"CANCELLED"}
        self.report({"INFO"}, f"Downloading MetaHuman for Blender {state['result']['version']}...")
        return {"FINISHED"}


def staged_ready() -> bool:
    staged = state["staged"]
    return bool(staged) and Path(staged["path"]).is_file() and install_repo()[0] is not None


class MFB_OT_update_install(bpy.types.Operator):
    """Install the downloaded update"""
    bl_idname = "mfb.update_install"
    bl_label = "Install Update"

    @classmethod
    def poll(cls, context):
        return staged_ready()

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=460)

    def draw(self, context):
        draw_install(self.layout)

    def execute(self, context):
        return {"FINISHED"}


def draw_install(layout) -> None:
    """The downloaded update and Blender's own Install button (run straight from the button, see the module)."""
    staged = state["staged"]
    col = layout.column()
    if not staged_ready():
        col.label(text="The downloaded update is gone: check for updates again.", icon="ERROR")
        return
    col.label(text=f"MetaHuman for Blender {staged['version']} is downloaded and checked.", icon="CHECKMARK")
    why = busy_reason()
    if why:
        col.label(text=why, icon="ERROR")
        col.operator("wm.url_open", text="Release Page", icon="URL").url = f"{RELEASES}/latest"
    row = col.row()
    row.enabled = why is None
    row.operator_context = "EXEC_DEFAULT"
    op = row.operator("extensions.package_install_files", text="Install", icon="IMPORT")
    op.filepath = staged["path"]
    op.repo = install_repo()[0]
    op.enable_on_install = True
    col.label(text="Save your work first. Blender reloads the add-on.")


def draw_menu_notice(layout) -> None:
    """The top-bar menu's update entries, when there is one to show."""
    result = state["result"]
    if staged_ready():
        layout.operator("mfb.update_install", text=f"Install Update {state['staged']['version']}", icon="IMPORT")
        layout.separator()
    elif result and result["status"] != "current":
        layout.operator("mfb.update_notice", text=f"Update Available: {result['version']}", icon="INFO")
        layout.separator()


CLASSES = (MFB_OT_check_updates, MFB_OT_update_notice, MFB_OT_update_install)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    try:
        prune_downloads(_downloads_root(), menu.addon_version())
    except OSError:
        pass
    if not bpy.app.background:
        start_daily()


def start_daily() -> None:
    """The daily check's timer: persistent, so opening a .blend file doesn't remove it."""
    if not bpy.app.timers.is_registered(_daily):
        bpy.app.timers.register(_daily, first_interval=STARTUP_DELAY, persistent=True)


def unregister():
    # A downloaded zip stays: Blender's installer unregisters the add-on before it reads the zip. The next
    # registration prunes it once it is installed or a day old.
    for fn in (_daily, poll):
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _reset()

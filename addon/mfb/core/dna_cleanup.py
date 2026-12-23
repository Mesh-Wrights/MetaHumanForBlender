"""Clean Up DNA Copies: which DNA files of a folder the .blend files there still name, and moving the rest away.

Every edit of the Expression Editor, Body Shape or the Pose Editor writes a new working copy of the DNA next to the
.blend file (`<original>_edit.dna`, `<original>_edit_2.dna`, ...: blender/pose_ui._new_working_copy) and none is ever
deleted. A .blend file names the DNA files it uses in its objects' custom properties, and Blender writes an ID property
string as its plain bytes, so a DNA file's name can be looked for in a .blend file without opening it in Blender: one
read of the file, a few seconds for a large one, where a Blender per file would take far longer. A compressed .blend
file is read through its compression: zstd (Blender 3.0 and later, with the `zstandard` package Blender bundles, or
Python's own `compression.zstd`) or gzip (older Blender).

A name counts where it is a whole file name: after a path separator, a NUL (the start of a string a .blend file holds)
or a quote, and not followed by a character a file name goes on with. The name is matched without regard to case
(Windows) and without its folder, so a .blend file that names a file of the same name in another folder, or one moved
since it was saved, counts as using it: the safe way round. A file that can't be read makes nothing count as unused.

Only working copies are offered for moving; any other DNA file (the one a character was assembled from, say) is listed
and left where it is. A copy is moved to UNUSED (never over a file there, never deleted) only once the scan says no
file uses it, and only when nothing scanned has changed since.

No bpy here: blender/dna_cleanup.py adds what the open file and this session's undo steps hold.
"""
from __future__ import annotations

import gzip
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

UNUSED = "Unused DNA"                            # the folder, next to the copies, that unused ones move to
WORKING_COPY = re.compile(r"^(?P<stem>.+)_edit(?:_(?P<n>[0-9]+))?\.dna$", re.IGNORECASE)
BLEND = re.compile(r"\.blend(?P<backup>[0-9]*)$", re.IGNORECASE)    # .blend, and its backups .blend1, .blend2, ...
CHUNK = 4 << 20                                  # bytes read at a time
GZIP_MAGIC, ZSTD_MAGIC, BLEND_MAGIC = b"\x1f\x8b", b"\x28\xb5\x2f\xfd", b"BLENDER"
SUFFIX = b".dna"                                 # every name looked for ends so (lowercase)
BEFORE = frozenset(b"/\\\x00\"'")                # what comes before a name in a path, or a string's start
# what a longer file name goes on with (0x80 and above: a character beyond ASCII, in UTF-8)
AFTER = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") | frozenset(range(0x80, 256))

IN_USE, BACKUPS, UNUSED_STATUS, NOT_COPY = "IN_USE", "BACKUPS", "UNUSED", "NOT_COPY"


class Unreadable(Exception):
    """A .blend file that can't be read: what it names is unknown."""


def is_working_copy(name: str) -> bool:
    return bool(WORKING_COPY.match(name))


def is_blend(name: str) -> bool:
    return bool(BLEND.search(name))


def is_backup(name: str) -> bool:
    m = BLEND.search(name)
    return bool(m and m.group("backup"))


def key(path) -> str:
    """A path as the open file's paths are compared: absolute, in the system's case."""
    return os.path.normcase(os.path.abspath(str(path)))


def size_text(size: float) -> str:
    """Bytes in KB, MB or GB, as Windows shows them (1 KB = 1024 bytes)."""
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("bytes", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return ""


def plural(n: int, word: str, words: str = "") -> str:
    return f"{n} {word if n == 1 else (words or word + 's')}"


# --------------------------------------------------------------------------- the files of a folder


def blend_files(folder: Path, subfolders: bool = True) -> list[Path]:
    """The .blend files and their backups in `folder` and, with `subfolders`, in the folders below it (not UNUSED,
    which holds DNA files only), sorted by their path. A folder that can't be listed is left out."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != UNUSED) if subfolders else []
        found += [Path(root) / f for f in files if is_blend(f) and (Path(root) / f).is_file()]
    return sorted(found, key=lambda p: str(p.relative_to(folder)).casefold())


def dna_files(folder: Path) -> list[Path]:
    """The .dna files of `folder` itself, sorted by name."""
    return sorted((p for p in folder.iterdir() if p.suffix.lower() == ".dna" and p.is_file()),
                  key=lambda p: p.name.casefold())


def stamp(path: Path) -> tuple[int, int]:
    """(size, modified time) of a file, to tell whether it changed."""
    st = path.stat()
    return st.st_size, st.st_mtime_ns


# --------------------------------------------------------------------------- reading a .blend file


def _zstd_reader(raw):
    try:
        from compression import zstd                # Python 3.14 and later
        return zstd.ZstdFile(raw, "rb")
    except ImportError:
        pass
    try:
        import zstandard                            # bundled with Blender
    except ImportError:
        raise Unreadable("it is compressed with zstd, which this Python can't read") from None
    return zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)


def open_blend(path: Path):
    """(stream of the .blend file's bytes, uncompressed; the file itself, whose position says how far it is read).
    Raises Unreadable: not a .blend file, or one that can't be opened."""
    try:
        raw = open(path, "rb")
    except OSError as exc:
        raise Unreadable(exc.strerror or str(exc)) from None
    try:
        magic = raw.read(4)
        raw.seek(0)
        if magic.startswith(GZIP_MAGIC):
            stream = gzip.GzipFile(fileobj=raw, mode="rb")
        elif magic == ZSTD_MAGIC:
            stream = _zstd_reader(raw)
        else:
            stream = raw
        head = stream.read(len(BLEND_MAGIC))
        if head != BLEND_MAGIC:
            raise Unreadable("it is not a .blend file")
        return stream, raw, head
    except Unreadable:
        raw.close()
        raise
    except Exception as exc:                        # a damaged compressed file
        raw.close()
        raise Unreadable(f"it is damaged ({exc})") from None


def fold(name: bytes) -> bytes:
    """A file name's UTF-8 bytes without regard to case, letters beyond ASCII (É, А) included: bytes.lower() alone
    leaves those as they are, and a file in use would look unused."""
    if name.isascii():
        return name.lower()
    try:
        return name.decode("utf-8").lower().encode("utf-8")
    except UnicodeDecodeError:
        return name.lower()


def _lengths(names) -> list[int]:
    """How long the names can be in a .blend file: the case of a letter can change its length in UTF-8."""
    out = set()
    for n in names:
        out |= {len(n), len(fold(n))}
        if not n.isascii():
            out.add(len(n.decode("utf-8", "replace").upper().encode("utf-8")))
    return sorted(out)


def _find(buf: bytes, left: set[bytes], lengths, end: bool) -> set[bytes]:
    """The names of `left` that `buf` holds whole: each place `buf` has SUFFIX is the end of a name of each length. A
    name that ends the buffer counts only at the end of the file: the next chunk may go on with it."""
    found = set()
    i = buf.find(SUFFIX)
    while i >= 0:
        e = i + len(SUFFIX)
        if (buf[e] not in AFTER) if e < len(buf) else end:
            for n in lengths:
                if e - n >= 1 and buf[e - n - 1] in BEFORE and (name := fold(buf[e - n:e])) in left:
                    found.add(name)
        i = buf.find(SUFFIX, i + 1)
    return found


def names_in(path: Path, names, on_read=None, chunk: int = CHUNK) -> set[bytes]:
    """Which of `names` (file names as UTF-8 bytes) the .blend file at `path` holds as a whole file name, each as
    fold() gives it.
    `on_read(bytes)` is called after each chunk with how far into the file (on disk) the read has gone. Stops once all
    are found. Raises Unreadable."""
    found: set[bytes] = set()
    for read in names_in_steps(path, names, found, chunk):
        if on_read:
            on_read(read)
    return found


def names_in_steps(path: Path, names, found: set, chunk: int = CHUNK):
    """names_in, a chunk at a time: adds to `found`, yields how far into the file it has read."""
    left, lengths = {fold(n) for n in names}, _lengths(names)
    if not left:
        return
    if not all(n.endswith(SUFFIX) for n in left):
        raise ValueError("only names ending in .dna are looked for")
    stream, raw, tail = open_blend(path)       # tail: what was read before the next chunk (here, the header)
    keep = lengths[-1] + 1                          # a name and the byte before it, read again with the next chunk
    try:
        while left:
            try:
                data = stream.read(chunk)
            except Exception as exc:                # a damaged compressed file, or a read error
                raise Unreadable(f"it is damaged or can't be read ({exc})") from None
            end = not data
            buf = tail + data.lower()
            new = _find(buf, left, lengths, end)
            if new:
                found |= new
                left -= new
            yield raw.tell() if not raw.closed else 0
            if end:
                break
            tail = buf[-keep:]
    finally:
        stream.close()
        raw.close()


# --------------------------------------------------------------------------- the scan


@dataclass
class DnaFile:
    path: Path
    size: int
    stamp: tuple[int, int]
    working: bool                               # a working copy: the only kind ever moved
    users: list[str] = field(default_factory=list)      # .blend files that name it (relative to the folder)
    backups: list[str] = field(default_factory=list)    # backups (.blend1, ...) that name it
    held: list[str] = field(default_factory=list)       # what of this Blender session needs it (blender/ fills it)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def status(self) -> str:
        if not self.working:
            return NOT_COPY
        if self.users or self.held:
            return IN_USE
        return BACKUPS if self.backups else UNUSED_STATUS

    def detail(self) -> str:
        """Which files use it, in words."""
        parts = []
        if self.held:
            parts.append("in use by " + ", ".join(self.held))
        if self.users:
            parts.append(("also " if parts else "in use ") + "by " + ", ".join(self.users))
        if self.backups:
            parts.append(("and " if parts else "only ") + "by the backup" + ("s " if len(self.backups) > 1 else " ")
                         + ", ".join(self.backups))
        if not parts:
            parts.append("not used by the files scanned")
        if not self.working:
            parts.append("not a working copy, so left where it is")
        return "; ".join(parts)


@dataclass
class Scan:
    folder: Path
    subfolders: bool
    files: list[DnaFile]
    blends: dict[str, tuple[int, int]]          # every .blend file read: its path relative to the folder -> stamp
    unreadable: list[tuple[str, str]]           # (.blend file, why) that couldn't be read
    cancelled: bool = False

    def unused(self) -> list[DnaFile]:
        return [f for f in self.files if f.status == UNUSED_STATUS]

    def count(self, status: str) -> int:
        return sum(f.status == status for f in self.files)

    def summary(self) -> str:
        if not self.files:
            return "No DNA file in this folder"
        total = sum(f.size for f in self.files)
        unused = self.unused()
        parts = [f"{plural(len(self.files), 'DNA file')}, {size_text(total)}, {plural(len(self.blends), '.blend file')}"
                 f" read: {self.count(IN_USE)} in use, {self.count(BACKUPS)} only by backups, {len(unused)} not used"
                 + (f" ({size_text(sum(f.size for f in unused))})" if unused else "")]
        if self.count(NOT_COPY):
            parts.append(f"{plural(self.count(NOT_COPY), 'is not a working copy', 'are not working copies')}")
        if self.unreadable:
            parts.append(f"{', '.join(n for n, _ in self.unreadable)} couldn't be read")
        return ", ".join(parts)

    def refusal(self) -> str:
        """Why the unused copies can't be moved now, or ''."""
        if self.cancelled:
            return "The scan was cancelled: click Scan again"
        if self.unreadable:
            name, why = self.unreadable[0]
            more = f" (and {plural(len(self.unreadable) - 1, 'other file')})" if len(self.unreadable) > 1 else ""
            return (f"{name} couldn't be read{more}: {why}. What it uses is unknown, so nothing is moved. Repair it or "
                    f"move it out of the folder, then click Scan again")
        if not self.blends:
            return (f"No .blend file in {self.folder}: the working copies here belong to .blend files elsewhere, "
                    f"so nothing is moved")
        return ""


class Scanner:
    """Scans a folder a step at a time, so Blender can stay usable and show how far it has gone: step() reads for about
    `budget` seconds and returns True when the scan is done; then `result` is the Scan."""

    def __init__(self, folder, subfolders: bool = True):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"No folder {self.folder}")
        self.subfolders = subfolders
        self.dna = dna_files(self.folder)
        self.names = {fold(f.name.encode("utf-8")): f for f in self.dna}
        self.wanted = [f.name.encode("utf-8") for f in self.dna]
        self.blend_paths = blend_files(self.folder, subfolders) if self.dna else []
        self.total = sum(_size(p) for p in self.blend_paths)
        self.done_bytes = 0
        self.uses: dict[bytes, list[str]] = {n: [] for n in self.names}
        self.backs: dict[bytes, list[str]] = {n: [] for n in self.names}
        self.blends: dict[str, tuple[int, int]] = {}
        self.unreadable: list[tuple[str, str]] = []
        self.index = 0
        self.current = None                     # the steps of the file being read
        self.found: set[bytes] = set()
        self.stamp = (0, 0)                     # of the file being read
        self.read_now = 0
        self.result: Scan | None = None
        self.cancelled = False

    def rel(self, path: Path) -> str:
        return path.relative_to(self.folder).as_posix()

    def progress(self) -> tuple[float, str]:
        """(fraction done, the file being read)."""
        frac = (self.done_bytes + self.read_now) / self.total if self.total else 1.0
        name = self.rel(self.blend_paths[self.index]) if self.index < len(self.blend_paths) else ""
        return min(frac, 1.0), name

    def cancel(self) -> None:
        self.cancelled = True

    def step(self, budget: float = 0.05) -> bool:
        if self.result is not None:
            return True
        until = time.perf_counter() + budget
        while not self.cancelled and self.index < len(self.blend_paths):
            path = self.blend_paths[self.index]
            if self.current is None:
                self.found, self.read_now = set(), 0
                try:
                    self.stamp = stamp(path)
                except OSError as exc:
                    self._fail(path, exc.strerror or str(exc))
                    continue
                self.current = names_in_steps(path, self.wanted, self.found)
            try:
                self.read_now = next(self.current)
            except StopIteration:
                self._finish(path)
            except Unreadable as exc:
                self._fail(path, str(exc))
            if time.perf_counter() >= until:
                return False
        self._close()
        return True

    def run(self) -> Scan:
        while not self.step(1.0):
            pass
        return self.result

    def _next(self, path: Path) -> None:
        self.done_bytes += _size(path)
        self.read_now, self.current = 0, None
        self.index += 1

    def _finish(self, path: Path) -> None:
        rel = self.rel(path)
        self.blends[rel] = self.stamp
        for n in self.found:
            (self.backs if is_backup(path.name) else self.uses)[n].append(rel)
        self._next(path)

    def _fail(self, path: Path, why: str) -> None:
        self.unreadable.append((self.rel(path), why))
        self._next(path)

    def _close(self) -> None:
        if self.current is not None:
            self.current.close()
            self.current = None
        files = []
        for n, path in self.names.items():
            try:
                st = stamp(path)
            except OSError:
                continue                        # gone since the folder was listed
            files.append(DnaFile(path, st[0], st, is_working_copy(path.name), self.uses[n], self.backs[n]))
        self.result = Scan(self.folder, self.subfolders, files, self.blends, self.unreadable, self.cancelled)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def scan(folder, subfolders: bool = True) -> Scan:
    return Scanner(folder, subfolders).run()


def hold(result: Scan, held: dict[str, str]) -> None:
    """Mark the DNA files `held` names ({key(path): what holds it}) as in use by that."""
    for f in result.files:
        why = held.get(key(f.path))
        f.held = [why] if why else []


# --------------------------------------------------------------------------- moving


def changed(result: Scan) -> str:
    """The first thing scanned that has changed since (a .blend file saved, added or removed, a DNA file changed), in
    words, or ''."""
    now = {}
    for p in blend_files(result.folder, result.subfolders):
        try:
            now[p.relative_to(result.folder).as_posix()] = stamp(p)
        except OSError:
            pass
    unread = {name for name, _ in result.unreadable}
    for rel in sorted(set(now) - set(result.blends) - unread):
        return f"{rel} has been added"
    for rel, st in sorted(result.blends.items()):
        if rel not in now:
            return f"{rel} has been moved or deleted"
        if now[rel] != st:
            return f"{rel} has been saved"
    return ""


def _free_name(folder: Path, name: str) -> Path:
    """`name` in `folder`, else `<stem> (2).dna`, `<stem> (3).dna`, ...: never a file that is there."""
    path, stem, n = folder / name, Path(name).stem, 1
    while os.path.lexists(path):
        n += 1
        path = folder / f"{stem} ({n}){Path(name).suffix}"
    return path


def _move(src: Path, dst: Path) -> None:
    """Move without ever writing over a file: Windows' rename refuses one; elsewhere a hard link does, where the file
    system has them."""
    if os.name == "nt":
        os.rename(src, dst)
        return
    try:
        os.link(src, dst)
    except FileExistsError:
        raise
    except OSError:
        if os.path.lexists(dst):
            raise FileExistsError(str(dst)) from None
        os.rename(src, dst)
        return
    os.unlink(src)


@dataclass
class Moved:
    moved: list[tuple[str, str, int]]           # (name, the name it has in UNUSED, size)
    left: list[tuple[str, str]]                 # (name, why it wasn't moved)

    @property
    def freed(self) -> int:
        return sum(size for _, _, size in self.moved)


def move_unused(result: Scan, held: dict[str, str] | None = None) -> Moved:
    """Move the working copies `result` found unused into UNUSED, next to them. Raises ValueError, moving nothing, when
    the scan can't say (see Scan.refusal) or something scanned has changed since. A copy that has changed since the
    scan, that `held` now names, or that can't be moved, is left where it is and said why."""
    why = result.refusal() or (f"{what} since the scan: click Scan again" if (what := changed(result)) else "")
    if why:
        raise ValueError(why)
    held = held or {}
    todo = result.unused()
    moved, left = [], []
    if not todo:
        return Moved(moved, left)
    target = result.folder / UNUSED
    target.mkdir(exist_ok=True)
    for f in todo:
        try:
            if stamp(f.path) != f.stamp:
                left.append((f.name, "it has changed since the scan"))
                continue
        except OSError:
            left.append((f.name, "it is gone"))
            continue
        if key(f.path) in held:
            left.append((f.name, f"in use by {held[key(f.path)]}"))
            continue
        for _ in range(100):                    # a file of that name may appear between the look and the move
            dst = _free_name(target, f.name)
            try:
                _move(f.path, dst)
            except FileExistsError:
                continue
            except OSError as exc:
                left.append((f.name, exc.strerror or str(exc)))
            else:
                moved.append((f.name, dst.name, f.size))
            break
    return Moved(moved, left)

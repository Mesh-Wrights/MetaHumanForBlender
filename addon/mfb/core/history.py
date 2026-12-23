"""DNA History: versions of a character's DNA files, kept in a folder next to the .blend file (no bpy).

A version is a plain copy of every DNA file the character has (its head and its body), with a note, made once and
never written again: its files are made read-only. The versions of a character live in

    <folder of the .blend>/DNA History/<character id>/<version>/
        version.json            {"note", "time", "name", "files": {role: file name}, "layers": [...]}
        head.dna, body.dna      byte copies of the DNA files in use when it was saved
        layers.npz              what each of the edit layers of "layers" adds to the head (when it has any)

The character id is on the character (blender/dna_history.py), so a duplicate of it, or the .blend saved under
another name in the same folder, finds the same versions. The list is read from the folder each time, so an undo or
an older .blend loses none. A version is written into a hidden folder and renamed into place once complete: one
that failed half-way never shows.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FOLDER = "DNA History"
MANIFEST = "version.json"
LAYERS = "layers.npz"
CHARACTER = "character.json"        # in a character's folder: its name, for whoever opens the folder
PART = ".part"                      # a version being written: never listed
ROLES = ("head", "body")


@dataclass
class Version:
    path: Path
    note: str = ""
    time: str = ""                  # when it was saved, local time, "YYYY-MM-DD HH:MM:SS"
    name: str = ""                  # the character's name then
    files: dict[str, str] = field(default_factory=dict)     # role: file name in the version's folder
    size: int = 0                   # bytes on disk
    problem: str = ""               # why it can't be restored, or ""
    layers: list[dict] | None = None    # the Edit Layers list then (see save), without what they add; None: not known

    @property
    def id(self) -> str:
        return self.path.name

    def file(self, role: str) -> Path:
        return self.path / self.files[role]

    def read_layers(self) -> list[dict] | None:
        """The Edit Layers list as it was saved, with what each layer adds ("entries"; None when that was lost then).
        None when it isn't known: a version of an older add-on, or one whose layers can't be read."""
        if self.layers is None:
            return None
        try:
            out, data = [], {}
            if any(la.get("entries") for la in self.layers):
                with np.load(self.path / LAYERS, allow_pickle=False) as f:
                    data = {k: f[k] for k in f.files}
            for la in self.layers:
                found = la.get("entries")
                if found is not None:
                    found = [{"mesh": str(e["mesh"]), "channel": str(e["channel"]), "i": data[f"i{e['n']}"],
                              "d": data[f"d{e['n']}"]} for e in found]
                out.append({**la, "entries": found})
            return out
        except Exception as exc:                        # noqa: BLE001 - a damaged file can fail in many ways
            print(f"[mfb] the edit layers of the version {self.path} can't be read: {exc!r}")
            return None


def new_id() -> str:
    """A character id: never the same for two characters, whatever their names."""
    return uuid.uuid4().hex[:16]


def character_folder(blend_folder: str | Path, character_id: str) -> Path:
    return Path(blend_folder) / FOLDER / character_id


def size_text(size: int) -> str:
    """Bytes as the panel shows them: 512 B, 3.4 KB, 48.2 MB."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return ""


def _read(folder: Path) -> Version:
    v = Version(folder)
    try:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        v.note, v.time, v.name = str(data.get("note", "")), str(data.get("time", "")), str(data.get("name", ""))
        v.files = {str(k): str(f) for k, f in dict(data["files"]).items()}
        if isinstance(data.get("layers"), list):
            v.layers = [dict(la) for la in data["layers"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        v.problem = f"its {MANIFEST} can't be read ({exc})"
    v.size = sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
    if not v.problem:
        if not v.files:
            v.problem = "it holds no DNA file"
        for role, name in v.files.items():
            if role not in ROLES or Path(name).name != name:
                v.problem = f"its {MANIFEST} names {role}: {name}, not a DNA file of its own"
            elif not (folder / name).is_file():
                v.problem = f"its {role} DNA ({name}) is missing"
            if v.problem:
                break
    return v


def versions(blend_folder: str | Path, character_id: str) -> list[Version]:
    """The character's versions, newest first. One that can't be restored is listed too, with its problem."""
    folder = character_folder(blend_folder, character_id)
    try:
        subs = [p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")]
    except OSError:
        return []
    found = []
    for sub in subs:
        try:
            found.append(_read(sub))
        except OSError as exc:                          # gone or locked while listing
            found.append(Version(sub, problem=str(exc)))
    return sorted(found, key=lambda v: (v.time, v.id), reverse=True)


def _writable(path: Path) -> None:
    for f in [path, *path.rglob("*")] if path.is_dir() else [path]:
        try:
            os.chmod(f, os.stat(f).st_mode | stat.S_IWRITE)
        except OSError:
            pass


def _remove(path: Path) -> None:
    """Delete a folder of ours, read-only files included (Windows won't delete those)."""
    if path.exists():
        _writable(path)
        shutil.rmtree(path)


def save(blend_folder: str | Path, character_id: str, name: str, note: str, files: dict[str, str | Path],
         now: float | None = None, layers: list[dict] | None = None) -> Version:
    """Save a version: a copy of each DNA file of `files` ({role: path}), with `note` and the head's Edit Layers list
    (`layers`: per layer its settings, plain values, and "entries", what it adds: [{mesh, channel, i, d}] or None).
    All or nothing: if a file can't be copied, nothing is left behind and the error is raised."""
    if not files:
        raise ValueError("No DNA file to save")
    for role, src in files.items():
        if role not in ROLES:
            raise ValueError(f"Not a role of a character: {role}")
        if not Path(src).is_file():
            raise FileNotFoundError(f"The {role} DNA {src} is missing")
    root = character_folder(blend_folder, character_id)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / CHARACTER).exists():
        try:
            (root / CHARACTER).write_text(json.dumps({"name": name}, indent=1), encoding="utf-8")
        except OSError:
            pass                                        # only a label for people
    stamp = time.localtime(time.time() if now is None else now)
    base, n = time.strftime("%Y%m%d-%H%M%S", stamp), 1
    final = root / base
    while final.exists():
        n += 1
        final = root / f"{base}-{n}"
    part = root / f".{final.name}{PART}"
    try:
        part.mkdir()
        names = {}
        for role, src in files.items():
            names[role] = f"{role}.dna"
            shutil.copyfile(src, part / names[role])
            if (part / names[role]).stat().st_size != Path(src).stat().st_size:
                raise OSError(f"The copy of {src} is incomplete")
        manifest = {"note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S", stamp), "name": name, "files": names}
        if layers is not None:
            arrays, listed = {}, []
            for la in layers:
                kept = la["entries"]
                if kept is not None:
                    kept = []
                    for entry in la["entries"]:
                        n = len(arrays) // 2
                        arrays[f"i{n}"], arrays[f"d{n}"] = np.asarray(entry["i"]), np.asarray(entry["d"])
                        kept.append({"mesh": entry["mesh"], "channel": entry["channel"], "n": n})
                listed.append({**la, "entries": kept})
            manifest["layers"] = listed
            if arrays:
                np.savez_compressed(part / LAYERS, **arrays)
        (part / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        for f in part.iterdir():
            os.chmod(f, stat.S_IREAD)                   # never written again
        os.replace(part, final)
    except BaseException:
        try:
            _remove(part)
        except OSError:
            pass
        raise
    return _read(final)


def delete(version: Version) -> None:
    """Remove a version and its files."""
    _remove(version.path)


def same_bytes(a: str | Path, b: str | Path) -> bool:
    """Whether two files hold the same bytes."""
    a, b = Path(a), Path(b)
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            ca, cb = fa.read(1 << 20), fb.read(1 << 20)
            if ca != cb:
                return False
            if not ca:
                return True

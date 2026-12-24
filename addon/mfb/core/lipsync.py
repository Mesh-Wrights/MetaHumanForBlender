"""Lip Sync Import: read the mouth shape timings of free lip sync tools and turn them into face board poses per frame.

No Blender here: blender/lipsync.py keys what this gives on the face board (or the raw attributes).

The files (each checked against the tool's own documentation or source):
- Rhubarb Lip Sync (README "Output formats"): TSV, one "<seconds>\\t<shape>" line per cue, the last line a closed mouth
  at the recording's end; JSON {"metadata": {"soundFile", "duration"}, "mouthCues": [{"start", "end", "value"}]}; XML
  <rhubarbResult><metadata><soundFile/><duration/></metadata><mouthCues><mouthCue start end>shape</mouthCue>...
  Its shapes are A-F, and G, H, X unless --extendedShapes leaves them out.
- The Moho switch file (.dat), written by Rhubarb (exporters/DatExporter.cpp) and Papagayo / Papagayo-NG
  (LipsyncDoc.py): a "MohoSwitch1" line, then "<frame> <shape>" lines. Frames count from 1 (frame 1 is 0 s), at the
  rate the file was made at (24 by default in both tools), which the file doesn't say. Shape names are the tool's set:
  Rhubarb's letters, or Preston Blair's (Rhubarb --datUsePrestonBlair, Papagayo's default), Fleming-Dobbs' or the
  CMU 39 phonemes (Papagayo-NG's phonemes/*.json).

The mouth shapes table (data/lip_sync_shapes.json, or a copy of it the user edits): each shape a face board pose
(GUI control -> value), and per shape set, the file's names -> the table's shapes.

Co-articulation: each mouth shape fades in over `smooth` frames around its first frame and out the same way around
the frame the next one starts, so neighbours cross-fade (the weights add up to 1). A shape shorter than the blend
never reaches full strength, as a quick sound in speech doesn't. Where more than two overlap the weights are scaled
to add up to 1, so the face is a blend of the shapes, never more.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "lip_sync_shapes.json"
FORMAT = "mfb_lip_sync_shapes"
VERSION = 1
AUTO = "AUTO"
# the sets tried, in this order, when the file doesn't say: Rhubarb's own formats are always Rhubarb's letters
DETECT_ORDER = ("Preston Blair", "Rhubarb", "Fleming-Dobbs", "CMU 39")
RHUBARB = "Rhubarb"
MOHO_HEADER = "MohoSwitch1"
# the GUI controls a mouth shape may hold (Store Shape keeps these): the mouth, jaw, tongue and teeth
MOUTH_PARTS = ("_mouth", "_jaw", "_tongue", "_teeth")
SOUND_TYPES = (".wav", ".ogg", ".flac", ".mp3", ".aif", ".aiff")


class LipSyncError(ValueError):
    """A file that can't be read, or a table that isn't one: the message says which and what to do."""


@dataclass
class Cue:
    start: float                # seconds from the start of the recording
    name: str                   # the shape's name as the file writes it


@dataclass
class Track:
    cues: list[Cue]             # in time order; each lasts until the next starts, the last one holds
    kind: str                   # "Rhubarb TSV", "Rhubarb JSON", "Rhubarb XML", "Moho switch file"
    sound: str = ""             # the recording the file names (Rhubarb's JSON and XML), "" if none
    duration: float | None = None

    @property
    def names(self) -> list[str]:
        return sorted({c.name for c in self.cues})


def is_mouth_control(gui_name: str) -> bool:
    return any(p in gui_name for p in MOUTH_PARTS)


# --------------------------------------------------------------------------- reading the files


def _number(text: str, what: str, line: int) -> float:
    try:
        v = float(text)
    except ValueError:
        raise LipSyncError(f"Line {line}: {what} {text!r} isn't a number") from None
    if not math.isfinite(v) or v < 0:
        raise LipSyncError(f"Line {line}: {what} {text!r} must be 0 or more")
    return v


def _ordered(cues: list[Cue]) -> list[Cue]:
    """Cues by start time; of cues at the same time the last one written counts (as a switch file plays them)."""
    out: dict[float, Cue] = {}
    for c in cues:
        out[round(c.start, 6)] = c
    return [out[t] for t in sorted(out)]


def parse_tsv(text: str) -> Track:
    cues = []
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) < 2:
            raise LipSyncError(f"Line {i} isn't '<seconds> <mouth shape>': {line[:40]!r}")
        cues.append(Cue(_number(parts[0], "the time", i), parts[1].strip()))
    if not cues:
        raise LipSyncError("The file has no mouth cues")
    return Track(_ordered(cues), "Rhubarb TSV")


def parse_json(text: str) -> Track:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LipSyncError(f"Not a JSON file ({exc.msg}, line {exc.lineno})") from None
    if not isinstance(data, dict) or not isinstance(data.get("mouthCues"), list):
        raise LipSyncError("A JSON file without \"mouthCues\": not Rhubarb Lip Sync's JSON output")
    cues = []
    for i, c in enumerate(data["mouthCues"], 1):
        if not isinstance(c, dict) or "start" not in c or "value" not in c:
            raise LipSyncError(f"Mouth cue {i} has no \"start\" or \"value\"")
        cues.append(Cue(_number(str(c["start"]), "the start", i), str(c["value"]).strip()))
    if not cues:
        raise LipSyncError("The file has no mouth cues")
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    end = data["mouthCues"][-1].get("end")
    return Track(_ordered(cues), "Rhubarb JSON", str(meta.get("soundFile") or ""),
                 _duration(meta.get("duration", end)))


def _duration(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def parse_xml(text: str) -> Track:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise LipSyncError(f"Not an XML file ({exc})") from None
    cue_nodes = root.findall("./mouthCues/mouthCue")
    if root.tag != "rhubarbResult" and not cue_nodes:
        raise LipSyncError(f"An XML file of <{root.tag}>, not Rhubarb Lip Sync's <rhubarbResult>")
    cues = []
    for i, node in enumerate(cue_nodes, 1):
        if node.get("start") is None:
            raise LipSyncError(f"Mouth cue {i} has no start")
        cues.append(Cue(_number(node.get("start"), "the start", i), (node.text or "").strip()))
    if not cues:
        raise LipSyncError("The file has no mouth cues")
    sound = root.findtext("./metadata/soundFile") or ""
    duration = _duration(root.findtext("./metadata/duration") or (cue_nodes[-1].get("end") if cue_nodes else None))
    return Track(_ordered(cues), "Rhubarb XML", sound.strip(), duration)


def parse_dat(text: str, fps: float) -> Track:
    if fps <= 0:
        raise LipSyncError("The switch file's frame rate must be above 0")
    lines = text.splitlines()
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None or lines[first].strip() != MOHO_HEADER:
        raise LipSyncError(f"A .dat file that doesn't start with {MOHO_HEADER}: not a Moho switch file")
    cues = []
    for i, line in enumerate(lines[first + 1:], first + 2):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 2:
            raise LipSyncError(f"Line {i} isn't '<frame> <mouth shape>': {line.strip()[:40]!r}")
        frame = _number(parts[0], "the frame", i)
        cues.append(Cue(max(frame - 1.0, 0.0) / fps, parts[1]))
    if not cues:
        raise LipSyncError("The switch file has no mouth shapes")
    return Track(_ordered(cues), "Moho switch file")


def parse(text: str, suffix: str = "", dat_fps: float = 24.0) -> Track:
    """The file's cues, by its content (and its extension where the content could be either)."""
    head = text.lstrip("\ufeff \t\r\n")
    if head.startswith(MOHO_HEADER) or suffix.lower() == ".dat":
        return parse_dat(head, dat_fps)
    if head.startswith("{"):
        return parse_json(head)
    if head.startswith("<"):
        return parse_xml(head)
    return parse_tsv(head)


def _text(raw: bytes) -> str | None:
    """A file's bytes as text: UTF-8, or UTF-16 when a byte order mark says so (what Windows PowerShell's > and
    Out-File write, and Notepad's "UTF-16"). None when they are neither."""
    try:
        return raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def read_track(path, dat_fps: float = 24.0) -> Track:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise LipSyncError(f"Couldn't read {path.name}: {exc.strerror or exc}") from None
    text = _text(raw)
    if text is None:
        text = raw.decode("latin-1")
    if "\0" in text:
        raise LipSyncError(f"{path.name} isn't a text file: choose the lip sync tool's TSV, JSON, XML or .dat output")
    return parse(text, path.suffix, dat_fps)


def sound_for(track: Track, path) -> Path | None:
    """The recording the cues were made from: the one the file names, if it is there (or beside the file), else a
    sound file of the same name beside it."""
    path = Path(path)
    if track.sound:
        named = Path(track.sound.replace("\\", "/"))
        for candidate in (Path(track.sound), path.parent / named.name):
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                pass
    for ext in SOUND_TYPES:
        for candidate in (path.with_suffix(ext), path.with_suffix(ext.upper())):
            if candidate.is_file():
                return candidate
    return None


# --------------------------------------------------------------------------- the shapes table


@dataclass
class Table:
    shapes: dict[str, dict[str, float]]            # shape -> {GUI control: value}
    labels: dict[str, str] = field(default_factory=dict)
    sets: dict[str, dict[str, str]] = field(default_factory=dict)  # set -> {name in a file: shape}

    def controls(self) -> list[str]:
        """Every GUI control a shape moves, in a stable order."""
        return sorted({c for pose in self.shapes.values() for c in pose})


def table_from_dict(data) -> Table:
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), dict):
        raise LipSyncError("Not a mouth shapes file: it has no \"shapes\"")
    if data.get("format", FORMAT) != FORMAT:
        raise LipSyncError(f"Not a mouth shapes file: its format is {data.get('format')!r}")
    try:
        version = int(data.get("version", VERSION))
    except (TypeError, ValueError, OverflowError):
        raise LipSyncError(f"Not a mouth shapes file: its version is {data.get('version')!r}, not a number") from None
    if version > VERSION:
        raise LipSyncError(f"A mouth shapes file of version {data.get('version')}: update the add-on to read it")
    shapes, labels = {}, {}
    for name, entry in data["shapes"].items():
        if not isinstance(entry, dict) or not isinstance(entry.get("controls", {}), dict):
            raise LipSyncError(f"Mouth shape {name!r} has no \"controls\" table")
        pose = {}
        for ctrl, value in entry.get("controls", {}).items():
            try:
                v = float(value)
            except (TypeError, ValueError, OverflowError):
                raise LipSyncError(f"Mouth shape {name!r}: {ctrl} is {value!r}, not a number") from None
            if not math.isfinite(v):
                raise LipSyncError(f"Mouth shape {name!r}: {ctrl} is {value!r}, not a number")
            pose[str(ctrl)] = v
        shapes[str(name)] = pose
        labels[str(name)] = str(entry.get("label", ""))
    if not shapes:
        raise LipSyncError("The mouth shapes file has no shapes")
    sets = {}
    if not isinstance(data.get("sets") or {}, dict):
        raise LipSyncError("The mouth shapes file's \"sets\" aren't a table of shape sets")
    for set_name, names in (data.get("sets") or {}).items():
        if not isinstance(names, dict):
            raise LipSyncError(f"Shape set {set_name!r} isn't a table of names")
        for key, s in names.items():
            if not isinstance(s, str):
                raise LipSyncError(f"Shape set {set_name!r}: {key} is {s!r}, not a shape's name")
        bad = sorted(s for s in names.values() if s not in shapes)
        if bad:
            raise LipSyncError(f"Shape set {set_name!r} names {', '.join(map(str, bad[:3]))}, which the file's "
                               f"\"shapes\" don't have")
        sets[str(set_name)] = {str(k): str(v) for k, v in names.items()}
    return Table(shapes, labels, sets)


def table_to_dict(table: Table) -> dict:
    return {"format": FORMAT, "version": VERSION,
            "about": "Mouth shapes for Lip Sync Import: each a face board pose (GUI control: value), and for each "
                     "lip sync tool's set of names, the shape each name gets",
            "shapes": {name: {"label": table.labels.get(name, ""),
                              "controls": {c: round(float(v), 4) for c, v in sorted(pose.items())}}
                       for name, pose in table.shapes.items()},
            "sets": table.sets}


def dump_table(table: Table) -> str:
    return json.dumps(table_to_dict(table), indent=1) + "\n"


def load_table(path=None) -> Table:
    """The table in `path`, or the built-in one (None or "")."""
    path = Path(path) if path else DATA
    try:
        text = _text(path.read_bytes())
    except OSError as exc:
        raise LipSyncError(f"Couldn't read the mouth shapes file {path.name}: {exc.strerror or exc}") from None
    if text is None:
        raise LipSyncError(f"The mouth shapes file {path.name} isn't UTF-8 text: save it as UTF-8 in your text "
                           f"editor, or choose the JSON file Save Shapes File wrote")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LipSyncError(f"The mouth shapes file {path.name} isn't JSON ({exc.msg}, line {exc.lineno})") from None
    return table_from_dict(data)


def set_shape(table: Table, shape: str, pose: dict[str, float], tolerance: float = 1e-4) -> Table:
    """The table with `shape` posed as `pose` (values nearer 0 than `tolerance` left out)."""
    shapes = dict(table.shapes)
    shapes[shape] = {c: round(float(v), 4) for c, v in sorted(pose.items()) if abs(v) >= tolerance}
    return Table(shapes, dict(table.labels), {k: dict(v) for k, v in table.sets.items()})


def _fold(names) -> dict[str, str]:
    return {n.casefold(): n for n in names}


def pick_set(table: Table, names, kind: str = "", wanted: str = AUTO) -> str:
    """The shape set the file's names belong to: `wanted`, or Rhubarb's for Rhubarb's own formats, or the first of
    DETECT_ORDER (then the table's own sets) that has every name, else the one that has the most."""
    if wanted != AUTO:
        if wanted not in table.sets:
            raise LipSyncError(f"The mouth shapes file has no {wanted!r} set: choose Auto or a set it has "
                               f"({', '.join(table.sets) or 'none'})")
        return wanted
    if not table.sets:
        raise LipSyncError("The mouth shapes file has no \"sets\" to read the file's names with")
    if kind.startswith("Rhubarb") and RHUBARB in table.sets:
        return RHUBARB
    order = [s for s in DETECT_ORDER if s in table.sets] + [s for s in table.sets if s not in DETECT_ORDER]
    folded = {n.casefold() for n in names}
    scores = [(len(folded & set(_fold(table.sets[s]))), -i, s) for i, s in enumerate(order)]
    full = [s for n, _, s in scores if n == len(folded)]
    return full[0] if full else max(scores)[2]


def resolve(table: Table, set_name: str, cues: list[Cue], fallback: str = "rest") -> tuple[list[str], list[str]]:
    """Each cue's shape in the table, and the file's names the set doesn't have (they get `fallback`, or the first
    shape)."""
    names = table.sets.get(set_name, {})
    lookup = {k.casefold(): v for k, v in names.items()}
    rest = fallback if fallback in table.shapes else next(iter(table.shapes))
    shapes, unknown = [], set()
    for c in cues:
        s = lookup.get(c.name.casefold())
        if s is None:
            unknown.add(c.name)
            s = rest
        shapes.append(s)
    return shapes, sorted(unknown)


# --------------------------------------------------------------------------- frames and blending


@dataclass
class Segment:
    start: int                  # the scene frame the shape is fully on (blending aside)
    end: int | None             # the frame the next one takes over; None: the last, which holds
    shape: str


def segments(cues: list[Cue], shapes: list[str], fps: float, start_frame: int) -> list[Segment]:
    """The cues on scene frames: each starts on the nearest frame; one that gets no frame of its own is left out, and
    neighbours with the same shape join."""
    if fps <= 0:
        raise LipSyncError("The scene's frame rate must be above 0")
    frames = [int(math.floor(start_frame + c.start * fps + 0.5)) for c in cues]
    out: list[Segment] = []
    for i, (f, s) in enumerate(zip(frames, shapes)):
        nxt = frames[i + 1] if i + 1 < len(frames) else None
        if nxt is not None and nxt <= f:
            continue                                # less than half a frame long
        if out and out[-1].shape == s:
            out[-1].end = nxt
            continue
        if out:
            out[-1].end = f
        out.append(Segment(f, nxt, s))
    return out


def blend_range(smooth: int) -> tuple[int, int]:
    """(frames before the change the blend starts, frames it takes). A change at frame f: the new shape is at full
    strength from f + len - before, so with Smooth 1 it is on at f exactly."""
    n = max(int(smooth), 1)
    return (n + 1) // 2, n


def weights(segs: list[Segment], frames: np.ndarray, smooth: int) -> np.ndarray:
    """(len(frames), len(segs)) weight of each segment on each frame, scaled where they add up to more than 1."""
    before, n = blend_range(smooth)
    t = np.asarray(frames, np.float64)[:, None]
    starts = np.array([s.start for s in segs], np.float64)[None, :]
    ends = np.array([np.inf if s.end is None else s.end for s in segs], np.float64)[None, :]
    rise = np.clip((t - (starts - before)) / n, 0.0, 1.0)
    fall = np.clip(((ends - before + n) - t) / n, 0.0, 1.0)
    w = np.minimum(rise, fall)
    total = w.sum(axis=1, keepdims=True)
    return w / np.maximum(total, 1.0)


def curves(table: Table, segs: list[Segment], controls: list[str], smooth: int, strength: float = 1.0,
           lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The frames to key and the controls' values on each: (frames (F,), values (F, len(controls))). From the first
    shape's blend in to the last change's blend out, both included. Values scaled by `strength`, then kept within
    [lo, hi] (the controls' ranges) when given."""
    if not segs:
        raise LipSyncError("No mouth shape lasts a frame at this frame rate")
    before, n = blend_range(smooth)
    col = {c: i for i, c in enumerate(controls)}
    poses = np.zeros((len(segs), len(controls)), np.float64)
    for k, s in enumerate(segs):
        for c, v in table.shapes[s.shape].items():
            if c in col:
                poses[k, col[c]] = v
    first = segs[0].start - before
    last = segs[-1].start - before + n
    frames = np.arange(first, max(last, first) + 1)
    # one segment at a time, over the frames it touches only: a long take has thousands of cues
    w_total = np.zeros(len(frames))
    acc = np.zeros((len(frames), len(controls)))
    for k, s in enumerate(segs):
        a = max(s.start - before, first)
        b = last if s.end is None else min(s.end - before + n, last)
        if b < a:
            continue
        f = np.arange(a, b + 1)
        w = weights([s], f, smooth)[:, 0] if s.end is not None else np.clip((f - (s.start - before)) / n, 0, 1)
        acc[f - first] += w[:, None] * poses[k]
        w_total[f - first] += w
    values = acc / np.maximum(w_total, 1.0)[:, None] * float(strength)
    if lo is not None and hi is not None:
        values = np.clip(values, np.asarray(lo, np.float64), np.asarray(hi, np.float64))
    return frames, values


def key_points(values: np.ndarray, tolerance: float = 1e-5) -> np.ndarray:
    """Which samples of one channel to key: the ends, and every frame where the curve bends (the others lie on the
    straight line between their neighbours). Keyed with smooth (auto clamped) handles, a ramp between two holds then
    eases in and out."""
    v = np.asarray(values, np.float64)
    if len(v) <= 2:
        return np.arange(len(v))
    if float(v.max() - v.min()) <= tolerance:
        return np.array([0, len(v) - 1])
    bend = np.abs(v[:-2] - 2 * v[1:-1] + v[2:]) > tolerance
    return np.concatenate([[0], np.nonzero(bend)[0] + 1, [len(v) - 1]])

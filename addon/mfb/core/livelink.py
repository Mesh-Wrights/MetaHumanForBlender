"""Live Link Face recordings: read the CSV file Epic's iPhone app saves with each take, resample it to the scene's
frame rate and turn its 52 ARKit values into MetaHuman raw face controls. No Blender here (blender/livelink.py keys
the result).

The file: a header line, then one line per sample:

    Timecode,BlendShapeCount,EyeBlinkLeft,...,TongueOut,HeadYaw,HeadPitch,HeadRoll,LeftEyeYaw,...,RightEyeRoll
    13:13:04:31.652,61,0.1236470118,...

The timecode is hours:minutes:seconds:frame.subframe, the subframe a fraction of a frame. The file doesn't say its
timecode rate (60 in the published takes we read, 30 samples a second on it, every other frame), so it is taken from
the highest frame number in the file unless given (a take that stays within one second doesn't show it: 60 is
assumed, and the take says so). Samples come at 30 or 60 a second, and a dropped one leaves a gap in the timecode.
BlendShapeCount is 61: the 52 ARKit values, then the head's and the eyes' yaw, pitch and roll, in radians (the eye
angles of those takes reach about 0.6, as eyes turn about 35 degrees).

MAPPING, from the ARKit names to the MetaHuman raw controls, is our own table, made by reading what each ARKit shape
does (Apple's ARFaceAnchor.BlendShapeLocation descriptions) beside what each MetaHuman control does on the face
board. Epic's own mapping is an Unreal asset that can't ship with the add-on. It is a first version to tune: a JSON
file of the same shape (see dump_mapping / load_mapping) replaces it for one import.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# the 52 ARKit values, in the order Live Link Face writes them
ARKIT_NAMES = (
    "EyeBlinkLeft", "EyeLookDownLeft", "EyeLookInLeft", "EyeLookOutLeft", "EyeLookUpLeft", "EyeSquintLeft",
    "EyeWideLeft", "EyeBlinkRight", "EyeLookDownRight", "EyeLookInRight", "EyeLookOutRight", "EyeLookUpRight",
    "EyeSquintRight", "EyeWideRight", "JawForward", "JawRight", "JawLeft", "JawOpen", "MouthClose", "MouthFunnel",
    "MouthPucker", "MouthRight", "MouthLeft", "MouthSmileLeft", "MouthSmileRight", "MouthFrownLeft",
    "MouthFrownRight", "MouthDimpleLeft", "MouthDimpleRight", "MouthStretchLeft", "MouthStretchRight",
    "MouthRollLower", "MouthRollUpper", "MouthShrugLower", "MouthShrugUpper", "MouthPressLeft", "MouthPressRight",
    "MouthLowerDownLeft", "MouthLowerDownRight", "MouthUpperUpLeft", "MouthUpperUpRight", "BrowDownLeft",
    "BrowDownRight", "BrowInnerUp", "BrowOuterUpLeft", "BrowOuterUpRight", "CheekPuff", "CheekSquintLeft",
    "CheekSquintRight", "NoseSneerLeft", "NoseSneerRight", "TongueOut")
HEAD_NAMES = ("HeadYaw", "HeadPitch", "HeadRoll")
EYE_ANGLE_NAMES = ("LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll", "RightEyeYaw", "RightEyePitch", "RightEyeRoll")
COLUMNS = ARKIT_NAMES + HEAD_NAMES + EYE_ANGLE_NAMES

TIMECODE_RATES = (24, 25, 30, 50, 60)       # the rate guessed: the lowest of these above the file's highest frame
ASSUMED_RATE = 60                           # the rate taken for a take that doesn't show its own: the app's usual one
GAP = 1.5                                   # a step this many times the usual one has dropped samples


def _swap(name: str) -> str:
    """Left <-> Right inside a name."""
    return name.replace("Left", "\0").replace("Right", "Left").replace("\0", "Right")


def _other_side(raw: str) -> str:
    """A MetaHuman control of the face's left side -> the same control of its right: the side letter at the end
    (L -> R, and UL -> UR, DL -> DR for the four lip corners), and a direction in the name (eyeLookRightL, the left
    eye looking to the face's right, -> eyeLookLeftR: the right eye looking toward the nose)."""
    raw = _swap(raw)
    return raw[:-1] + "R" if raw.endswith("L") else raw


def _sides(left: dict) -> dict:
    """A table written for the face's left side, with its right side added: each ARKit name ending in Left gets its
    Right twin (unless the table names that too), with its controls on the other side (_other_side)."""
    out = {}
    for name, targets in left.items():
        out[name] = dict(targets)
        twin = name[:-4] + "Right"
        if name.endswith("Left") and twin not in left:
            out[twin] = {_other_side(r): w for r, w in targets.items()}
    return out


# ARKit name -> {MetaHuman raw control (the face root attribute, CTRL_expressions.<name>): weight}. Our own table
# (see the module's docstring). The raw value is the sum of weight x ARKit value over the ARKit names that name it,
# kept within 0..1. Left and Right are the face's own sides, as the L and R of the MetaHuman controls.
_ALL4 = ("UL", "UR", "DL", "DR")
MAPPING: dict[str, dict[str, float]] = _sides({
    # eyes: the look shapes say which way each eye turns, In toward the nose. The left eye looking in looks to the
    # face's right
    "EyeBlinkLeft": {"eyeBlinkL": 1.0},
    "EyeLookDownLeft": {"eyeLookDownL": 1.0},
    "EyeLookInLeft": {"eyeLookRightL": 1.0},
    "EyeLookOutLeft": {"eyeLookLeftL": 1.0},
    "EyeLookUpLeft": {"eyeLookUpL": 1.0},
    "EyeSquintLeft": {"eyeSquintInnerL": 1.0},
    "EyeWideLeft": {"eyeWidenL": 1.0},
    "CheekSquintLeft": {"eyeCheekRaiseL": 1.0},
    # brows
    "BrowDownLeft": {"browDownL": 1.0, "browLateralL": 0.3},
    "BrowOuterUpLeft": {"browRaiseOuterL": 1.0},
    "BrowInnerUp": {"browRaiseInL": 1.0, "browRaiseInR": 1.0},
    # nose
    "NoseSneerLeft": {"noseWrinkleL": 1.0},
    # jaw
    "JawOpen": {"jawOpen": 1.0},
    "JawForward": {"jawFwd": 1.0},
    "JawLeft": {"jawLeft": 1.0},
    "JawRight": {"jawRight": 1.0},
    # mouth: a smile is a corner pull and a little cheek raise
    "MouthSmileLeft": {"mouthCornerPullL": 1.0, "eyeCheekRaiseL": 0.25},
    "MouthFrownLeft": {"mouthCornerDepressL": 1.0},
    "MouthDimpleLeft": {"mouthDimpleL": 1.0},
    "MouthStretchLeft": {"mouthStretchL": 1.0},
    "MouthPressLeft": {"mouthLipsPressL": 1.0},
    "MouthLowerDownLeft": {"mouthLowerLipDepressL": 1.0},
    "MouthUpperUpLeft": {"mouthUpperLipRaiseL": 1.0},
    "MouthLeft": {"mouthLeft": 1.0},
    "MouthRight": {"mouthRight": 1.0},
    "MouthClose": {f"mouthLipsTogether{c}": 1.0 for c in _ALL4},
    "MouthFunnel": {f"mouthFunnel{c}": 1.0 for c in _ALL4},
    "MouthPucker": {**{f"mouthLipsPurse{c}": 1.0 for c in _ALL4}, **{f"mouthLipsTowards{c}": 0.4 for c in _ALL4}},
    "MouthRollLower": {"mouthLowerLipRollInL": 1.0, "mouthLowerLipRollInR": 1.0},
    "MouthRollUpper": {"mouthUpperLipRollInL": 1.0, "mouthUpperLipRollInR": 1.0},
    "MouthShrugLower": {"jawChinRaiseDL": 1.0, "jawChinRaiseDR": 1.0},
    "MouthShrugUpper": {"jawChinRaiseUL": 1.0, "jawChinRaiseUR": 1.0},
    "CheekPuff": {"mouthCheekBlowL": 1.0, "mouthCheekBlowR": 1.0},
    "TongueOut": {"tongueOut": 1.0},
})

REGIONS = ("brows", "eyes", "mouth", "jaw")


def region(raw: str) -> str | None:
    """The region whose strength scales a raw control: brows, eyes (the lids and the cheek raise, not where the eyes
    look: that is the Eyes option's), jaw, or mouth (the lips, cheeks, nose and tongue)."""
    if raw.startswith("brow"):
        return "brows"
    if raw.startswith("eyeLook"):
        return None
    if raw.startswith("eye"):
        return "eyes"
    if raw.startswith("jaw"):
        return "jaw"
    return "mouth"


# the head turn, on the neck and head bones, each a share of it (they add up to the whole turn)
HEAD_SHARE = (("neck_01", 0.2), ("neck_02", 0.3), ("head", 0.5))


class LiveLinkError(ValueError):
    """Why a file can't be read as a Live Link Face recording. Nothing was keyed."""


# --------------------------------------------------------------------------- the file


@dataclass
class Take:
    times: np.ndarray                       # seconds from the first sample, rising
    values: dict                            # column name -> values per sample (the ARKit names, head and eyes)
    timecode_rate: int                      # the timecode's frames per second
    start: str                              # the first sample's timecode as written
    sample_rate: float                      # samples per second (the usual step)
    dropped: int = 0                        # samples missing in the gaps
    gaps: int = 0                           # how many gaps
    longest_gap: float = 0.0                # seconds
    skipped: int = 0                        # lines that couldn't be read (too short, not numbers)
    reordered: int = 0                      # lines out of time order, or at a time read already (the first stays)
    rate_assumed: bool = False              # the timecode rate is ASSUMED_RATE: the take doesn't show its own
    missing: list = field(default_factory=list)    # ARKit names the file has no column for (read as 0)

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0


def parse_timecode(text: str) -> tuple[int, int, int, int, float]:
    """'13:13:04:31.652' -> (13, 13, 4, 31, 0.652): hours, minutes, seconds, frame and the fraction of a frame. A drop
    frame ';' separator reads as ':'."""
    t = text.strip().replace(";", ":")
    parts = t.split(":")
    if len(parts) != 4:
        raise ValueError(f"not a timecode: {text!r}")
    frame, _, sub = parts[3].partition(".")
    h, m, s, f = int(parts[0]), int(parts[1]), int(parts[2]), int(frame)
    fraction = float("0." + sub) if sub else 0.0
    if min(h, m, s, f) < 0 or m > 59 or s > 59 or (sub and not sub.isdigit()):
        raise ValueError(f"not a timecode: {text!r}")
    return h, m, s, f, fraction


def guess_timecode_rate(highest_frame: int) -> int:
    """The timecode rate for a file whose highest frame number is this: the lowest usual rate above it."""
    for rate in TIMECODE_RATES:
        if highest_frame < rate:
            return rate
    raise LiveLinkError(f"Its timecode counts frames up to {highest_frame}, more than {TIMECODE_RATES[-1]} a second: "
                        f"choose the Timecode Rate")


def _rows(text: str) -> list:
    """The file's lines as lists of fields, blank lines left out. Each line is read on its own: no field of a take
    runs over lines, so a stray quote (a file edited by hand, or cut by a sync tool) spoils its own line and not the
    lines after it. None stands for a line the csv module refuses (a field longer than its limit)."""
    rows = []
    for line in text.splitlines():
        try:
            row = next(csv.reader([line]), [])
        except csv.Error:
            rows.append(None)
            continue
        if any(c.strip() for c in row):
            rows.append(row)
    return rows


def read_take(source, timecode_rate: int = 0) -> Take:
    """Read a Live Link Face CSV file (a path, or its text). `timecode_rate` 0 guesses it from the frame numbers
    (Take.rate_assumed says when they can't tell). Raises LiveLinkError when it isn't such a file."""
    if isinstance(source, (str, Path)) and not (isinstance(source, str) and "\n" in source):
        try:
            text = Path(source).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise LiveLinkError(f"Can't read {Path(source).name}: {exc}") from exc
    else:
        text = str(source).lstrip("\ufeff")
    rows = _rows(text)
    if not rows or rows[0] is None or rows[0][0].strip().lower() != "timecode":
        raise LiveLinkError("Not a Live Link Face recording: its first line doesn't start with Timecode. Choose the "
                            ".csv file of a take (Live Link Face > takes > the take's folder)")
    header = [c.strip().lower() for c in rows[0]]
    where = {n: header.index(n.lower()) for n in COLUMNS if n.lower() in header}
    found = [n for n in ARKIT_NAMES if n in where]
    if not found:
        raise LiveLinkError("Not a Live Link Face recording: it has none of the 52 ARKit columns (EyeBlinkLeft, "
                            "JawOpen, ...)")
    columns = list(where.values())
    face = [j for j, n in enumerate(where) if n in ARKIT_NAMES]
    texts, stamps, samples, skipped = [], [], [], 0
    for r in rows[1:]:
        if r is None:
            skipped += 1
            continue
        try:
            stamp = parse_timecode(r[0])
            sample = [float(r[i]) if i < len(r) and r[i].strip() else np.nan for i in columns]
        except ValueError:
            skipped += 1
            continue
        if all(np.isnan(sample[j]) for j in face):     # a line cut short
            skipped += 1
            continue
        texts.append(r[0].strip())
        stamps.append(stamp)
        samples.append(sample)
    if not stamps:
        raise LiveLinkError("The recording has no samples: no line after the first has a timecode and values")
    data = np.nan_to_num(np.asarray(samples, np.float64), nan=0.0)
    highest = max(s[3] for s in stamps)
    rate = timecode_rate or guess_timecode_rate(highest)
    # the highest frame number is a second's last (or near it) only in a take that goes from one second into the
    # next. One that stays within a second shows just that its rate is above its highest frame: 20 samples of a
    # 60 fps timecode would be read as 24 fps and play 2.5 times too slowly
    assumed = not timecode_rate and rate < ASSUMED_RATE and len({s[:3] for s in stamps}) == 1
    if assumed:
        rate = ASSUMED_RATE
    if highest >= rate:
        raise LiveLinkError(f"Its timecode counts frames up to {highest}, more than a {rate} fps timecode has: "
                            f"choose another Timecode Rate, or Auto")
    secs = np.array([(h * 60 + m) * 60 + s + (f + sub) / rate for h, m, s, f, sub in stamps], np.float64)
    day = 24 * 3600.0
    for i in range(1, len(secs)):               # a take over midnight goes on counting
        if secs[i] < secs[i - 1] - day / 2:
            secs[i:] += day
    back = int(np.sum(np.diff(secs) < -1e-9))   # lines earlier than the one before them
    order = np.argsort(secs, kind="stable")
    keep = np.ones(len(order), bool)
    keep[1:] = np.diff(secs[order]) > 1e-9      # of lines at the same time, the first stays
    order = order[keep]
    secs, data = secs[order], data[order]
    times = secs - secs[0]
    steps = np.diff(times)
    step = float(np.median(steps)) if len(steps) else 1.0 / rate
    big = steps > GAP * step
    values = {n: data[:, j] for j, n in enumerate(where)}
    for n in COLUMNS:
        values.setdefault(n, np.zeros(len(times)))
    return Take(times=times, values=values, timecode_rate=rate, start=texts[int(order[0])], sample_rate=1.0 / step,
                dropped=int(np.sum(np.round(steps[big] / step) - 1)), gaps=int(big.sum()),
                longest_gap=float(steps[big].max()) if big.any() else 0.0, skipped=skipped,
                reordered=back + int((~keep).sum()), rate_assumed=assumed,
                missing=[n for n in ARKIT_NAMES if n not in where])


# --------------------------------------------------------------------------- to the scene's frames


def frame_count(take: Take, fps: float) -> int:
    """Frames the take fills at `fps`, its first sample on the first."""
    return int(np.floor(take.duration * fps + 1e-6)) + 1


def resample(take: Take, fps: float) -> dict:
    """Each column at the scene's frames (k / fps seconds from the first sample), linear between the samples: a gap
    of dropped samples is filled in straight."""
    at = np.arange(frame_count(take, fps)) / fps
    return {n: np.interp(at, take.times, v) for n, v in take.values.items()}


def smooth(values: dict, frames: int) -> dict:
    """A moving average over 2 x frames + 1 frames (the ends held), to take out jitter. 0 leaves the values."""
    if frames <= 0:
        return values
    k = np.ones(2 * frames + 1) / (2 * frames + 1)
    return {n: np.convolve(np.pad(v, frames, mode="edge"), k, mode="valid") for n, v in values.items()}


def neutralise(values: dict, index: int) -> dict:
    """Take the face at rest (the values at frame `index`) off the whole take: each ARKit value goes from its rest
    value (0) to 1 (1), and the head's and eyes' angles are counted from the rest pose."""
    out = {}
    for n, v in values.items():
        rest = float(v[index])
        if n in ARKIT_NAMES:
            out[n] = np.clip((v - rest) / (1.0 - rest), 0.0, 1.0) if rest < 1.0 - 1e-6 else np.zeros_like(v)
        else:
            out[n] = v - rest
    return out


def mirror(values: dict) -> dict:
    """The take mirrored: left and right swapped, the turns to the side (yaw, roll) the other way."""
    out = {}
    for n, v in values.items():
        out[_swap(n)] = -v if n.endswith(("Yaw", "Roll")) else v
    return out


def to_raw(values: dict, mapping: dict | None = None, eyes: bool = True, strengths: dict | None = None) -> dict:
    """The raw controls (face root attribute names) and their values per frame, from the ARKit values. Every control
    the mapping names gets a curve. `eyes` False leaves out where the eyes look (the EyeLook shapes); `strengths`
    scales each region ({"brows": 1.0, ...}). Values stay within 0..1."""
    mapping = MAPPING if mapping is None else mapping
    strengths = strengths or {}
    n = len(next(iter(values.values()))) if values else 0
    out: dict[str, np.ndarray] = {}
    for name, targets in mapping.items():
        if not eyes and name.startswith("EyeLook"):
            continue
        v = values.get(name)
        for raw, weight in targets.items():
            acc = out.setdefault(raw, np.zeros(n))
            if v is not None:
                acc += weight * v
    for raw, v in out.items():
        out[raw] = np.clip(v * strengths.get(region(raw), 1.0), 0.0, 1.0)
    return out


# --------------------------------------------------------------------------- the head turn


def _axis(axis: str, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    o, z = np.ones_like(angle), np.zeros_like(angle)
    if axis == "x":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m, np.float64), (0, 1), (-2, -1))


def head_turn(yaw, pitch, roll) -> np.ndarray:
    """(n, 3, 3) rotations in the character's axes as Blender holds them (x: the face's left, y: back, z: up), from
    the take's head angles in radians. Read from the eye angles of recorded takes (they turn with the look shapes):
    a positive yaw turns to the face's right, a positive pitch down. A positive roll tilts to the face's left: the
    takes we have hold no head turn, so this one is our guess (Mirror turns yaw and roll the other way)."""
    yaw, pitch, roll = (np.asarray(a, np.float64) for a in (yaw, pitch, roll))
    return _axis("z", -yaw) @ _axis("x", pitch) @ _axis("y", roll)


def _part(r: np.ndarray, share: float) -> np.ndarray:
    """(n, 3, 3) rotations turned `share` of the way: about the same axis, by that part of the angle."""
    tr = np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(tr)
    axis = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    length = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.where(length > 1e-12, axis / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])
    a = share * angle
    c, s = np.cos(a)[..., None, None], np.sin(a)[..., None, None]
    k = np.zeros(r.shape)
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    k[..., 1, 0], k[..., 2, 0], k[..., 2, 1] = axis[..., 2], -axis[..., 1], axis[..., 0]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def bone_turns(values: dict, rests: dict) -> dict:
    """bone name -> (n, 3, 3) rotation in its own axes (what its pose rotation holds), for the bones of HEAD_SHARE
    found in `rests` (bone name -> its 3x3 rest orientation in the armature's axes). Each bone turns its share of the
    head turn, about the same axis: together they turn the head the whole way."""
    whole = head_turn(*(values[n] for n in HEAD_NAMES))
    out = {}
    for bone, share in HEAD_SHARE:
        rest = rests.get(bone)
        if rest is None:
            continue
        b = np.asarray(rest, np.float64)
        out[bone] = b.T @ _part(whole, share) @ b
    return out


# --------------------------------------------------------------------------- the table as a file


def dump_mapping(mapping: dict | None = None) -> str:
    """The table as JSON, to edit and load again with load_mapping."""
    mapping = MAPPING if mapping is None else mapping
    return json.dumps({"format": "mfb_live_link_face_mapping", "version": 1,
                       "about": "ARKit name -> {MetaHuman raw control: weight}. The raw value is the sum of weight x "
                                "ARKit value, kept within 0..1.",
                       "mapping": {k: mapping[k] for k in sorted(mapping)}}, indent=1)


def load_mapping(source) -> dict:
    """A table from a JSON file (a path, or its text) written by dump_mapping, or a bare {ARKit name: {control:
    weight}}. Raises LiveLinkError when it isn't one."""
    try:
        text = Path(source).read_text(encoding="utf-8-sig") if isinstance(source, Path) or (
            isinstance(source, str) and not source.lstrip().startswith("{")) else str(source)
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LiveLinkError(f"Can't read the mapping file: {exc}") from exc
    table = data.get("mapping", data) if isinstance(data, dict) else None
    ok = isinstance(table, dict) and table and all(
        isinstance(k, str) and isinstance(v, dict) and all(isinstance(r, str) and isinstance(w, (int, float))
                                                           and not isinstance(w, bool) for r, w in v.items())
        for k, v in table.items())
    if not ok:
        raise LiveLinkError("The mapping file isn't a table of ARKit name -> {MetaHuman control: weight}")
    unknown = sorted(set(table) - set(ARKIT_NAMES))
    if unknown:
        raise LiveLinkError(f"The mapping file names {', '.join(unknown[:3])}, not ARKit names of Live Link Face")
    return {k: {r: float(w) for r, w in v.items()} for k, v in table.items()}

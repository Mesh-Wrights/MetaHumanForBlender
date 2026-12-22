"""Hand poses for the MetaHuman body: the built-in ones, mirroring, blending and the pose file (numpy only).

A pose turns the 15 segment joints of a hand (thumb, index, middle, ring and pinky, 01 to 03), each by a rotation
relative to its rest pose, in the joint's own frame: what a Blender pose bone's rotation holds on a rig whose bone
frames are the DNA's joint frames. Every MetaHuman body has these joints and frames, so a pose works on any of them.
The metacarpals and the many helper joints of the hand aren't posed: the body's RigLogic moves the helpers from the
segment joints (their correctives), so the knuckles keep their shape.

A pose is kept for the hand it was made on (`side`); the other hand gets it mirrored across the character's
left-right plane, through the rest frames of both hands (mirror_rotation).

Rotations are quaternions (w, x, y, z), as Blender's. On a MetaHuman hand, local Z is the axis every segment curls
about (toward the palm when positive, on the left hand), Y the one a finger spreads about (toward the thumb when
positive, on the left hand) and X runs along the bone. The built-in poses are made of these turns (`_SPEC`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS = ("01", "02", "03")
JOINTS = tuple(f"{f}_{s}" for f in FINGERS for s in SEGMENTS)       # without their side
SIDES = ("l", "r")
FORMAT = "MetaHuman for Blender hand poses"
VERSION = 1
IDENTITY = (1.0, 0.0, 0.0, 0.0)
MIRROR_AXIS = 0                     # a character's left-right axis, in Blender's armature space (its left is +X)


class PoseFileError(ValueError):
    """A pose file that can't be read: what is wrong with it, said for the user."""


@dataclass
class HandPose:
    name: str
    side: str                                           # "l" or "r": the hand the rotations are for
    rotations: dict[str, tuple] = field(default_factory=dict)       # JOINTS entry -> (w, x, y, z)
    builtin: bool = False
    icon: str = "HAND"


def joint_name(base: str, side: str) -> str:
    """'index_01', 'l' -> 'index_01_l'."""
    return f"{base}_{side}"


def other_side(side: str) -> str:
    return "r" if side == "l" else "l"


# ------------------------------------------------------------------------------------------------ quaternions


def quat(q) -> np.ndarray:
    """A unit quaternion (w, x, y, z) as float64, on the side of w >= 0."""
    q = np.asarray(q, np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("not a rotation")
    q = q / n
    return -q if q[0] < 0 else q


def axis_angle(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    h = math.radians(degrees) / 2.0
    return np.array([math.cos(h), *(a * math.sin(h))])


def mul(a, b) -> np.ndarray:
    """The rotation b, then a (as matrices: A @ B)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def to_matrix(q) -> np.ndarray:
    w, x, y, z = quat(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def from_matrix(m) -> np.ndarray:
    """The quaternion of a rotation matrix (the nearest rotation's, for one a little off)."""
    u, _, vt = np.linalg.svd(np.asarray(m, np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        raise ValueError("a reflection, not a rotation")
    k = np.array([[r[0, 0] - r[1, 1] - r[2, 2], r[1, 0] + r[0, 1], r[2, 0] + r[0, 2], r[2, 1] - r[1, 2]],
                  [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], r[2, 1] + r[1, 2], r[0, 2] - r[2, 0]],
                  [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]) / 3.0
    vals, vecs = np.linalg.eigh(k)
    x, y, z, w = vecs[:, int(np.argmax(vals))]
    return quat((w, x, y, z))


def slerp(a, b, t: float) -> np.ndarray:
    """From rotation a (t = 0) to b (t = 1), the short way."""
    a, b = quat(a), quat(b)
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        return quat(a + t * (b - a))
    theta = math.acos(min(d, 1.0))
    s = math.sin(theta)
    return quat(a * (math.sin((1 - t) * theta) / s) + b * (math.sin(t * theta) / s))


def angle(a, b) -> float:
    """Degrees between two rotations."""
    a, b = quat(a), quat(b)
    d = mul(a * [1, -1, -1, -1], b)                 # b after the inverse of a
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(d[1:])), abs(float(d[0]))))


# ------------------------------------------------------------------------------------------------ sides


def mirror_rotation(q, rest_from, rest_to, axis: int = MIRROR_AXIS) -> np.ndarray:
    """The rotation (relative to rest, in its own frame) that a joint with the rest frame `rest_to` needs to do the
    mirror image of what `q` does on a joint with the rest frame `rest_from`. Rest frames: 3x3 rotations of each joint
    at rest, in the character's space, whose left-right axis is `axis`. Any frames work: a pair made as mirror images
    of each other (the MetaHuman hands) gives a rotation of the same size."""
    m = np.eye(3)
    m[axis, axis] = -1.0
    c = np.asarray(rest_to, np.float64).T @ m @ np.asarray(rest_from, np.float64)
    return from_matrix(c @ to_matrix(q) @ c.T)


def for_side(pose: HandPose, side: str, rest: dict) -> dict[str, np.ndarray]:
    """{joint name: rotation} that puts the hand `side` ("l" or "r") in the pose: its own rotations on the hand it was
    made on, mirrored ones on the other. `rest`: {joint name: 3x3 rest frame in the character's space} of both hands'
    segment joints (only those mirrored to are needed). A joint the pose doesn't name stays at rest."""
    out = {}
    for base in JOINTS:
        q = pose.rotations.get(base, IDENTITY)
        if side == pose.side:
            out[joint_name(base, side)] = quat(q)
        else:
            src, dst = joint_name(base, pose.side), joint_name(base, side)
            out[dst] = mirror_rotation(q, rest[src], rest[dst])
    return out


def blend(current: dict, target: dict, strength: float) -> dict[str, np.ndarray]:
    """{joint: rotation} `strength` of the way from each joint's current rotation to its target (0: as it is, 1: the
    target)."""
    t = min(max(float(strength), 0.0), 1.0)
    return {j: slerp(current.get(j, IDENTITY), q, t) for j, q in target.items()}


# ------------------------------------------------------------------------------------------------ built-in poses

# Each joint: (curl, spread, twist) in degrees, about local Z, Y and X. Joints not given stay at rest. Made for this
# project, from the anatomy of a hand: fingers curl most at the middle joint, less at the knuckle and the tip.
_CURLED = {"01": (70, 0, 0), "02": (95, 0, 0), "03": (60, 0, 0)}


def _finger(c1, c2, c3, spread=0.0):
    return {"01": (c1, spread, 0), "02": (c2, 0, 0), "03": (c3, 0, 0)}


_SPEC = (
    ("Rest", "Every finger straight, as the body's rest pose", "VIEW_PAN", {}),
    ("Relaxed", "A hand at ease, fingers softly bent", "HAND", {
        "thumb": {"01": (3, 6, 0), "02": (6, 0, 0), "03": (8, 0, 0)},
        "index": _finger(6, 8, 4, 1), "middle": _finger(9, 11, 5),
        "ring": _finger(12, 13, 6, -1), "pinky": _finger(15, 15, 7, -2)}),
    ("Fist", "Every finger curled in, the thumb over the index and middle fingers", "MOD_PHYSICS", {
        "thumb": {"01": (20, 32, 20), "02": (35, 0, 0), "03": (45, 0, 0)},
        "index": _finger(*(_CURLED[s][0] for s in SEGMENTS), 4), "middle": _finger(72, 98, 60),
        "ring": _finger(75, 98, 60, -3), "pinky": _finger(78, 95, 58, -6)}),
    ("Point", "The index finger straight, the others curled, the thumb over the middle finger", "FORWARD", {
        "thumb": {"01": (18, 30, 18), "02": (30, 0, 0), "03": (35, 0, 0)},
        "index": _finger(0, -4, -2, 3), "middle": _finger(72, 98, 60),
        "ring": _finger(75, 98, 60, -3), "pinky": _finger(78, 95, 58, -6)}),
    ("Open", "Fingers straight and spread wide, the thumb out", "FULLSCREEN_ENTER", {
        "thumb": {"01": (-12, -10, 0), "02": (-8, 0, 0), "03": (-10, 0, 0)},
        "index": _finger(-6, -8, -4, 12), "middle": _finger(-6, -8, -4, 2),
        "ring": _finger(-6, -8, -4, -9), "pinky": _finger(-6, -8, -4, -20)}),
    ("Pinch", "The tips of the thumb and index finger together, the other fingers relaxed", "PIVOT_CURSOR", {
        "thumb": {"01": (12, 35, 25), "02": (20, 0, 0), "03": (15, 0, 0)},
        "index": _finger(38, 48, 22, -2), "middle": _finger(30, 40, 20),
        "ring": _finger(32, 42, 22, -3), "pinky": _finger(36, 44, 24, -6)}),
    ("Thumbs Up", "A fist with the thumb straight up", "SORT_DESC", {
        "thumb": {"01": (-10, -5, 0), "02": (-10, 0, 0), "03": (-8, 0, 0)},
        "index": _finger(72, 98, 60, 4), "middle": _finger(72, 98, 60),
        "ring": _finger(75, 98, 60, -3), "pinky": _finger(78, 95, 58, -6)}),
    ("Cylinder Grip", "Fingers and thumb round a handle or a glass, about 4 cm across", "MESH_CYLINDER", {
        "thumb": {"01": (15, 35, 25), "02": (25, 0, 0), "03": (25, 0, 0)},
        "index": _finger(45, 60, 35, 2), "middle": _finger(48, 62, 35),
        "ring": _finger(52, 64, 36, -2), "pinky": _finger(56, 66, 38, -4)}),
    ("Ball Grip", "Fingers spread round a ball, the thumb opposite them", "MESH_UVSPHERE", {
        "thumb": {"01": (8, 35, 25), "02": (15, 0, 0), "03": (15, 0, 0)},
        "index": _finger(30, 35, 20, 10), "middle": _finger(32, 36, 20, 2),
        "ring": _finger(34, 38, 22, -7), "pinky": _finger(36, 40, 24, -15)}),
    ("Flat Grip", "Fingers straight from the knuckles, the thumb opposite them: holding a book or a plate",
     "MESH_PLANE", {
         "thumb": {"01": (10, 30, 20), "02": (5, 0, 0), "03": (5, 0, 0)},
         "index": _finger(55, 5, 2), "middle": _finger(58, 5, 2),
         "ring": _finger(60, 5, 2), "pinky": _finger(62, 5, 2)}),
)


def rotation(curl: float, spread: float = 0.0, twist: float = 0.0) -> np.ndarray:
    """A segment joint's rotation from its turns in degrees: the twist along the bone, then the curl, then the spread
    (as matrices: Y(spread) @ Z(curl) @ X(twist))."""
    return quat(mul(axis_angle((0, 1, 0), spread), mul(axis_angle((0, 0, 1), curl), axis_angle((1, 0, 0), twist))))


def from_turns(turns: dict) -> dict[str, tuple]:
    """{finger: {segment: (curl, spread, twist)}} -> rotations by JOINTS entry, every joint given (rest when not
    turned)."""
    out = {}
    for f in FINGERS:
        for s in SEGMENTS:
            t = turns.get(f, {}).get(s)
            out[f"{f}_{s}"] = tuple(float(v) for v in (rotation(*t) if t else IDENTITY))
    return out


def builtin_poses() -> list[HandPose]:
    """The poses that come with the add-on, for the left hand."""
    return [HandPose(name, "l", from_turns(turns), builtin=True, icon=icon) for name, _, icon, turns in _SPEC]


def builtin_descriptions() -> dict[str, str]:
    return {name: text for name, text, _, _ in _SPEC}


# ------------------------------------------------------------------------------------------------ the pose file


def to_data(poses) -> dict:
    """What a pose file holds, for json.dump."""
    return {"format": FORMAT, "version": VERSION,
            "poses": [{"name": p.name, "side": p.side,
                       "rotations": {j: [round(float(v), 7) for v in quat(p.rotations.get(j, IDENTITY))]
                                     for j in JOINTS}}
                      for p in poses]}


def to_json(poses) -> str:
    return json.dumps(to_data(poses), indent=1)


def from_data(data, where: str = "The file") -> list[HandPose]:
    """The poses of a pose file's contents (json.load), or PoseFileError saying what is wrong. Joints it doesn't
    name stay at rest; names it has that aren't segment joints are left out."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise PoseFileError(f"{where} isn't a hand pose file of MetaHuman for Blender")
    version = data.get("version")
    if not isinstance(version, int) or version > VERSION:
        raise PoseFileError(f"{where} was saved by a newer version of MetaHuman for Blender (pose file version "
                            f"{version}): update the add-on to read it")
    items = data.get("poses")
    if not isinstance(items, list):
        raise PoseFileError(f"{where} has no list of poses")
    out, seen = [], set()
    for i, item in enumerate(items):
        what = f"Pose {i + 1} of {where.lower() if where == 'The file' else where}"
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise PoseFileError(f"{what} has no name")
        name = item["name"].strip()
        what = f"Pose '{name}' in {where.lower() if where == 'The file' else where}"
        if item.get("side") not in SIDES:
            raise PoseFileError(f"{what} doesn't say which hand it is for (side: \"l\" or \"r\")")
        rotations = item.get("rotations")
        if not isinstance(rotations, dict):
            raise PoseFileError(f"{what} has no rotations")
        got = {}
        for j in JOINTS:
            if j not in rotations:
                continue
            q = rotations[j]
            try:
                if not isinstance(q, (list, tuple)) or len(q) != 4:
                    raise ValueError
                got[j] = tuple(float(v) for v in quat([float(v) for v in q]))
            except (TypeError, ValueError):
                raise PoseFileError(f"{what}: the rotation of {j} isn't 4 numbers (w, x, y, z) of a rotation") from None
        if name.casefold() in seen:
            raise PoseFileError(f"{where} has two poses named '{name}'")
        seen.add(name.casefold())
        out.append(HandPose(name, item["side"], got))
    return out


def from_json(text: str, where: str = "The file") -> list[HandPose]:
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise PoseFileError(f"{where} isn't a JSON file ({exc})") from None
    return from_data(data, where)


def merge(mine, new) -> tuple[list[HandPose], int, int]:
    """(poses, added, replaced): `mine` with the poses of `new`, a pose of the same name (in any case) replaced in its
    place, the others added at the end."""
    out = list(mine)
    added = replaced = 0
    for p in new:
        at = next((i for i, q in enumerate(out) if q.name.casefold() == p.name.casefold()), None)
        if at is None:
            out.append(p)
            added += 1
        else:
            out[at] = p
            replaced += 1
    return out, added, replaced

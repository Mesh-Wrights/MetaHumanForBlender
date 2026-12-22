"""Hand Range of Motion: the poses of an animation that bends every finger and the wrist (numpy only, no bpy).

The poses come from the body DNA where it has them: each RBF corrective pose of a hand joint (hand, thumb, index,
middle, ring and pinky, 01 to 03) gives the rotation its solver is set up for, so the animation reaches every
corrective exactly (`correctives`). On a MetaHuman body these are each segment's curl (70, 80 and 90 degrees; the
thumb's 50, 50 and 90), the first segment's push back (90 degrees), and the wrist down 90 and up 20 and 90, all about
the joint's own Z axis. Solvers that measure a twist angle (the `_half` ones) are left out: they blend between
their poses along the twist, and their 120-degree poses are the ends of that blend, not angles a finger reaches. A
corrective made in the Pose Editor is picked up the same way, and one of several hand joints at once gets a pose of
its own.

What the DNA has no corrective for comes from the hand's rest frames (`rest`: joint name -> 4x4 rest matrix in the
armature's space, the frame in its columns, the joint at the fourth): the spread (each finger turns in the plane of
the palm, away from the middle finger), the fist, the thumb across the palm toward the little finger's knuckle, and
the wrist toward the thumb and toward the little finger. A segment with no curl corrective curls by CURL_DEGREES
about the axis its finger's other segments curl about (Z on a MetaHuman), and a wrist with no corrective bends by
WRIST_DEGREES.

Every rotation is relative to the joint's rest, in its own frame: what a Blender pose bone holds on a rig whose bone
frames are the DNA's joint frames. Quaternions are (w, x, y, z), as Blender's, with w >= 0.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import rbf as R

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS = ("01", "02", "03")
SIDES = ("l", "r")
SECTIONS = ("FINGERS", "SPREAD", "FIST", "THUMB", "WRIST")      # what to include, in the order they play
GROUPS = ("hand", *FINGERS)
KINDS = ("curl", "push", "down", "up")                          # named in a corrective pose: its kind, else "other"

# a segment's curl when the DNA has no curl corrective for it (01, 02, 03), as the MetaHuman body's are
CURL_DEGREES = {"thumb": (50.0, 50.0, 90.0), "index": (70.0, 80.0, 90.0), "middle": (70.0, 80.0, 90.0),
                "ring": (70.0, 80.0, 90.0), "pinky": (70.0, 80.0, 90.0)}
WRIST_DEGREES = {"down": 70.0, "up": 60.0}                      # without wrist correctives
SPREAD_DEGREES = {"thumb": 25.0, "index": 15.0, "middle": 0.0, "ring": -12.0, "pinky": -20.0}    # + toward the thumb
WRIST_SIDE_DEGREES = {"thumb": 20.0, "little finger": 30.0}     # the wrist toward each side
FIST_THUMB = 0.5            # in the fist, the thumb goes this share of the way across the palm, its tip half curled
ACROSS_LIFT = 0.35          # the thumb across the palm aims this far off the palm (times the knuckles' span)
SAME_DEGREES = 0.5          # a corrective pose within this of the rest is the rest (`default`)

_JOINT = re.compile(r"^(hand|thumb|index|middle|ring|pinky)(?:_(0[123]))?_([lr])$")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class HandRomError(ValueError):
    """The hand can't be posed: what is missing, said for the user."""


def joint_name(group: str, side: str, segment: str | None = None) -> str:
    """('index', 'l', '01') -> 'index_01_l'; ('hand', 'r') -> 'hand_r'."""
    return f"{group}_{segment}_{side}" if segment else f"{group}_{side}"


def parse_joint(name: str):
    """'index_02_l' -> ('index', '02', 'l'); 'hand_r' -> ('hand', None, 'r'); anything else -> None."""
    m = _JOINT.match(name)
    if m is None or (m.group(1) == "hand") == bool(m.group(2)):
        return None
    return m.group(1), m.group(2), m.group(3)


def side_name(side: str) -> str:
    return "left" if side == "l" else "right"


# ------------------------------------------------------------------------------------------------ quaternions


def quat(q) -> np.ndarray:
    """A unit quaternion (w, x, y, z), on the side of w >= 0."""
    q = np.asarray(q, np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        return IDENTITY.copy()
    q = q / n
    return -q if q[0] < 0 else q


def axis_angle(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or degrees == 0.0:
        return IDENTITY.copy()
    h = math.radians(degrees) / 2.0
    return quat([math.cos(h), *(a / n * math.sin(h))])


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


def degrees_of(q) -> float:
    """How far a rotation turns, in degrees."""
    q = quat(q)
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(q[1:])), abs(float(q[0]))))


def axis_of(q) -> np.ndarray:
    """A rotation's axis (unit), (0, 0, 1) for none."""
    v = quat(q)[1:]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def angle_between(a, b) -> float:
    """Degrees between two rotations."""
    a, b = quat(a), quat(b)
    return degrees_of(mul(a * [1, -1, -1, -1], b))


# ------------------------------------------------------------------------------------------------ correctives


@dataclass
class Corrective:
    """One RBF pose of the body DNA on hand joints: the rotation of each of its solver's driver joints."""
    pose: str                       # the DNA's pose name ("index_l_01_curl_070")
    solver: str
    side: str
    group: str                      # "hand" or a finger: the first driver's
    kind: str                       # KINDS entry, or "other"
    rotations: dict[str, np.ndarray]        # driver joint -> (w, x, y, z)

    @property
    def degrees(self) -> float:
        return max(degrees_of(q) for q in self.rotations.values())


def _kind(pose_name: str) -> str:
    words = re.split(r"[^a-z]+", pose_name.lower())
    return next((k for k in KINDS if k in words), "other")


def correctives(dna) -> list[Corrective]:
    """Every RBF pose of the DNA whose solver is driven by hand joints of one side only, by their rotations, and
    whose rotation isn't the rest, in the DNA's order. Solvers measuring a twist angle are left out (see the module
    docstring), and so is a solver with a driver that isn't a hand joint, or not by its four quaternion controls."""
    r = getattr(dna, "rbf", None)
    if r is None or not r.solvers:
        return []
    names = dna.definition.raw_control_names
    out = []
    for s in r.solvers:
        if s.distance_method == R.DIST_TWIST:
            continue
        idx = [int(i) for i in s.raw_control_indices]
        drivers: dict[str, dict[str, int]] = {}
        for k, c in enumerate(idx):
            joint, _, comp = names[c].rpartition(".")
            drivers.setdefault(joint, {})[comp] = k
        parsed = {j: parse_joint(j) for j in drivers}
        if not drivers or any(p is None for p in parsed.values()) \
                or any(set(c) != {"qx", "qy", "qz", "qw"} for c in drivers.values()) \
                or len({p[2] for p in parsed.values()}) != 1:
            continue
        values = np.asarray(s.raw_control_values, np.float64).reshape(-1, max(len(idx), 1))
        first = parse_joint(next(iter(drivers)))
        for p, row in zip(s.pose_indices, values):
            rots = {j: quat([row[c["qw"]], row[c["qx"]], row[c["qy"]], row[c["qz"]]]) for j, c in drivers.items()}
            if all(degrees_of(q) < SAME_DEGREES for q in rots.values()):
                continue
            name = r.poses[int(p)].name
            out.append(Corrective(name, s.name, first[2], first[0], _kind(name) if len(rots) == 1 else "other",
                                  rots))
    return out


# ------------------------------------------------------------------------------------------------ the hand's shape


class _Hand:
    """One hand's rest frames and the directions read from them, in the armature's space."""

    def __init__(self, rest: dict, side: str, curl_axes: dict[str, np.ndarray]):
        self.side = side
        need = [joint_name("hand", side)] + [joint_name(f, side, s) for f in FINGERS for s in SEGMENTS]
        missing = [j for j in need if j not in rest]
        if missing:
            raise HandRomError(f"The body has no {', '.join(missing[:3])}{'...' if len(missing) > 3 else ''}: "
                               f"Hand Range of Motion needs a MetaHuman body's hand joints")
        self.m = {j: np.asarray(rest[j], np.float64).reshape(4, 4) for j in need}
        self.curl_axes = curl_axes          # joint -> the local axis it curls about (unit, + toward the palm)
        knuckles = self.pos(joint_name("index", side, "01")) - self.pos(joint_name("pinky", side, "01"))
        self.span = float(np.linalg.norm(knuckles))
        if self.span < 1e-9:
            raise HandRomError(f"The {side_name(side)} hand's index and little finger knuckles are at the same "
                               f"place: the hand can't be posed")
        self.toward_thumb = knuckles / self.span
        index = joint_name("index", side, "01")
        self.palmar = _unit(np.cross(self.frame(index) @ self.curl_axis(index), self.direction("index")))

    def j(self, group: str, segment: str | None = None) -> str:
        return joint_name(group, self.side, segment)

    def pos(self, joint: str) -> np.ndarray:
        return self.m[joint][:3, 3]

    def frame(self, joint: str) -> np.ndarray:
        f = self.m[joint][:3, :3]
        return f / np.linalg.norm(f, axis=0)            # a scaled armature: its frame's axes, unit length

    def curl_axis(self, joint: str) -> np.ndarray:
        return self.curl_axes.get(joint, np.array([0.0, 0.0, 1.0]))

    def direction(self, finger: str) -> np.ndarray:
        """Along the finger's first segment, at rest."""
        return _unit(self.pos(self.j(finger, "02")) - self.pos(self.j(finger, "01")))

    def tip(self, finger: str) -> np.ndarray:
        """About where the finger ends: past its last joint by as much as the segment before it is long."""
        a, b = self.pos(self.j(finger, "02")), self.pos(self.j(finger, "03"))
        return b + (b - a)

    def turn(self, joint: str, axis_world, degrees: float) -> np.ndarray:
        """The local rotation that turns the joint about an axis of the armature's space."""
        return axis_angle(self.frame(joint).T @ np.asarray(axis_world, np.float64), degrees)

    def swing(self, joint: str, v_from, v_to, share: float = 1.0) -> np.ndarray:
        """The local rotation that turns the direction v_from toward v_to (armature space) by `share` of the angle
        between them, about the axis square to both."""
        a, b = _unit(v_from), _unit(v_to)
        axis = np.cross(a, b)
        if np.linalg.norm(axis) < 1e-9:
            return IDENTITY.copy()
        return self.turn(joint, axis, share * math.degrees(math.atan2(np.linalg.norm(axis), float(a @ b))))

    def toward_side(self, joint: str, v, degrees: float) -> np.ndarray:
        """Turn the joint so the direction v goes toward the thumb (degrees > 0) or the little finger (< 0), in the
        plane of the palm."""
        return self.turn(joint, np.cross(v, self.toward_thumb), degrees)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


# ------------------------------------------------------------------------------------------------ the poses


@dataclass
class Pose:
    label: str                                      # "Index curl", "Wrist up 2"...
    section: str                                    # SECTIONS entry
    rotations: dict[str, np.ndarray] = field(default_factory=dict)  # joint -> (w, x, y, z)
    reaches: list[str] = field(default_factory=list)                # the DNA correctives it reaches exactly


def _title(group: str) -> str:
    return "Wrist" if group == "hand" else group.capitalize()


def _side_poses(cors: list[Corrective], hand: _Hand, include) -> list[Pose]:
    side = hand.side
    mine = [c for c in cors if c.side == side]
    single = [c for c in mine if len(c.rotations) == 1]
    poses: list[Pose] = []

    def from_correctives(group: str, section: str) -> None:
        """A pose per kind (curl, push...), the joints' correctives of that kind sorted by angle: several of one
        joint (the wrist up 20 and 90) each get a pose; a corrective of several joints, or of no kind, its own."""
        ours = [c for c in single if c.group == group]
        kinds = [k for k in KINDS if any(c.kind == k for c in ours)] + \
            sorted({c.kind for c in ours if c.kind not in KINDS})
        if group != "hand" and "curl" not in kinds:
            kinds.insert(0, "curl")
        if group == "hand":
            kinds = [k for k in ("down", "up") if k not in kinds] + kinds
        for kind in kinds:
            if kind == "other":
                continue
            per_joint: dict[str, list[Corrective]] = {}
            for c in ours:
                if c.kind == kind:
                    per_joint.setdefault(next(iter(c.rotations)), []).append(c)
            for lst in per_joint.values():
                lst.sort(key=lambda c: c.degrees)
            count = max((len(v) for v in per_joint.values()), default=0)
            if kind == "curl" and group != "hand":
                count = max(count, 1)
            if kind in ("down", "up") and group == "hand" and not per_joint:
                axis = hand.curl_axis(hand.j("hand"))
                sign = 1.0 if kind == "down" else -1.0
                poses.append(Pose(f"Wrist {kind}", section,
                                  {hand.j("hand"): axis_angle(axis * sign, WRIST_DEGREES[kind])}))
                continue
            for i in range(count):
                pose = Pose(f"{_title(group)} {kind}", section)
                for joint, lst in per_joint.items():
                    c = lst[min(i, len(lst) - 1)]
                    pose.rotations[joint] = c.rotations[joint]
                    if i < len(lst):
                        pose.reaches.append(c.pose)
                if count > 1:           # "Wrist up 20°", "Wrist up 90°"
                    pose.label += f" {round(max(degrees_of(q) for q in pose.rotations.values()))}°"
                if kind == "curl" and group != "hand":
                    for k, seg in enumerate(SEGMENTS):
                        joint = hand.j(group, seg)
                        if joint not in pose.rotations:
                            pose.rotations[joint] = axis_angle(hand.curl_axis(joint), CURL_DEGREES[group][k])
                poses.append(pose)
        for c in ours:
            if c.kind == "other":
                poses.append(Pose(f"{_title(group)} {c.pose}", section, dict(c.rotations), [c.pose]))

    if "FINGERS" in include:
        for f in FINGERS:
            from_correctives(f, "FINGERS")
        for c in mine:
            if len(c.rotations) > 1:
                poses.append(Pose(c.pose, "FINGERS", dict(c.rotations), [c.pose]))
    if "SPREAD" in include:
        pose = Pose("Spread", "SPREAD")
        for f in FINGERS:
            if SPREAD_DEGREES[f]:
                pose.rotations[hand.j(f, "01")] = hand.toward_side(hand.j(f, "01"), hand.direction(f),
                                                                    SPREAD_DEGREES[f])
        poses.append(pose)
    curls = _curls(single, hand)
    if "FIST" in include:
        pose = Pose("Fist", "FIST")
        for f in FINGERS[1:]:
            for seg in SEGMENTS:
                pose.rotations[hand.j(f, seg)] = curls[hand.j(f, seg)]
        pose.rotations[hand.j("thumb", "01")] = _across(hand, FIST_THUMB)
        for seg in SEGMENTS[1:]:
            joint = hand.j("thumb", seg)
            pose.rotations[joint] = axis_angle(axis_of(curls[joint]), degrees_of(curls[joint]) * FIST_THUMB)
        poses.append(pose)
    if "THUMB" in include:
        poses.append(Pose("Thumb across the palm", "THUMB", {hand.j("thumb", "01"): _across(hand, 1.0)}))
    if "WRIST" in include:
        from_correctives("hand", "WRIST")
        wrist = hand.j("hand")
        forward = _unit(hand.pos(hand.j("middle", "01")) - hand.pos(wrist))
        for name, sign in (("thumb", 1.0), ("little finger", -1.0)):
            poses.append(Pose(f"Wrist toward the {name}", "WRIST",
                              {wrist: hand.toward_side(wrist, forward, sign * WRIST_SIDE_DEGREES[name])}))
    return poses


def _curls(single: list[Corrective], hand: _Hand) -> dict[str, np.ndarray]:
    """Each finger segment's largest curl corrective, else its CURL_DEGREES."""
    out = {}
    for f in FINGERS:
        for k, seg in enumerate(SEGMENTS):
            joint = hand.j(f, seg)
            found = [c for c in single if c.kind == "curl" and joint in c.rotations]
            out[joint] = max(found, key=lambda c: c.degrees).rotations[joint] if found else \
                axis_angle(hand.curl_axis(joint), CURL_DEGREES[f][k])
    return out


def _across(hand: _Hand, share: float) -> np.ndarray:
    """thumb_01 turned so the thumb's tip points at the little finger's knuckle, lifted off the palm by
    ACROSS_LIFT of the knuckles' span (`share` of the way)."""
    base = hand.pos(hand.j("thumb", "01"))
    target = hand.pos(hand.j("pinky", "01")) + hand.palmar * ACROSS_LIFT * hand.span
    return hand.swing(hand.j("thumb", "01"), hand.tip("thumb") - base, target - base, share)


def curl_axes(cors: list[Corrective]) -> dict[str, np.ndarray]:
    """joint -> the local axis its curl correctives turn about (+ toward the palm); a finger segment without one
    takes its finger's, then any finger's, else Z."""
    out: dict[str, np.ndarray] = {}
    for c in cors:
        if c.kind == "curl" and len(c.rotations) == 1:
            joint, q = next(iter(c.rotations.items()))
            out.setdefault(joint, axis_of(q))
    any_axis = next(iter(out.values()), np.array([0.0, 0.0, 1.0]))
    for side in SIDES:
        for f in FINGERS:
            own = next((out[joint_name(f, side, s)] for s in SEGMENTS if joint_name(f, side, s) in out), any_axis)
            for s in SEGMENTS:
                out.setdefault(joint_name(f, side, s), own)
        wrist = [c for c in cors if c.group == "hand" and c.side == side and c.kind == "down"
                 and len(c.rotations) == 1]
        out.setdefault(joint_name("hand", side), axis_of(next(iter(wrist[0].rotations.values()))) if wrist
                       else any_axis)
    return out


def plan(cors: list[Corrective], rest: dict, sides, include) -> list[Pose]:
    """The poses of the animation, in the order they play: those of each side in `sides` ("l", "r") together, a
    pose of both hands where both have it (by label). `include`: SECTIONS entries. Raises HandRomError for a hand
    without a MetaHuman's joints."""
    axes = curl_axes(cors)
    merged: dict[str, Pose] = {}
    for side in sides:
        seen: dict[str, int] = {}
        for p in _side_poses(cors, _Hand(rest, side, axes), set(include)):
            seen[p.label] = seen.get(p.label, 0) + 1
            if seen[p.label] > 1:                           # two poses of one hand under one label: both play
                p.label += f" ({seen[p.label]})"
            into = merged.setdefault(p.label, Pose(p.label, p.section))
            into.rotations.update(p.rotations)
            into.reaches += p.reaches
    order = {s: i for i, s in enumerate(SECTIONS)}
    return sorted(merged.values(), key=lambda p: order[p.section])       # stable: within a section, as made


def joints(poses: list[Pose]) -> list[str]:
    """Every joint the poses turn, sorted."""
    return sorted({j for p in poses for j in p.rotations})


def timing(count: int, start: int, step: int) -> list[tuple[int, int, int]]:
    """(rest before, the pose, rest after) frames of each of `count` poses, one after another, `step` frames each
    (at least 2), from `start`."""
    step = max(int(step), 2)
    return [(start + i * step, start + i * step + step // 2, start + (i + 1) * step) for i in range(count)]


def unreached(cors: list[Corrective], poses: list[Pose], sides) -> list[str]:
    """The correctives of the hands in `sides` that no pose reaches (with FINGERS and WRIST included: none)."""
    reached = {r for p in poses for r in p.reaches}
    return [c.pose for c in cors if c.side in sides and c.pose not in reached]

"""Finger Controls: sliders that curl and spread the fingers of a MetaHuman hand (numpy only).

Each hand gets sliders: Curl and Spread per finger (thumb, index, middle, ring and pinky), and Fist, Spread All and
Thumb Across for the whole hand. A slider turns the segment joints of its finger (01, 02, 03), each by its own share
(CURL_DEGREES, SPREAD_DEGREES, ACROSS_DEGREES at 1), about the axis of the joint's own frame that it bends on. The
hand sliders add to the finger ones (FIST_SHARE, SPREAD_ALL_SHARE, FIST_ACROSS); what they give together is held to
the finger slider's range.

The axes are read from the joints' rest frames, once per body (plan), so any body with a MetaHuman's hand joints works:

- Curl: the way the finger is already bent at rest (MetaHuman fingers are a little bent), from its chain of joints.
- Spread: across the curl, positive away from the middle finger (the middle finger toward the index); the thumb in
  the plane of the palm, away from the index.
- Thumb Across: the thumb's first joint, toward the side the fingers curl to (the palm), positive across it.

Each turn is about the frame axis nearest to that axis (on a MetaHuman hand, Z for a curl, Y for a spread), with its
sign. A turn applies after the joint's own rotation (the pose or keys it has), as if on a child: rotation @ turn.

Everything is in one space, the armature's: `rest` maps a joint's name to its rest matrix there (4x4, the frame in
its columns, the joint at its fourth).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS = ("01", "02", "03")
SIDES = ("l", "r")

# how far each segment (01, 02, 03) turns at Curl 1, in degrees: the last two a little less than the first
CURL_DEGREES = {"thumb": (15.0, 40.0, 55.0), "index": (75.0, 70.0, 55.0), "middle": (75.0, 70.0, 55.0),
                "ring": (75.0, 70.0, 55.0), "pinky": (75.0, 70.0, 55.0)}
SPREAD_DEGREES = {"thumb": 25.0, "index": 15.0, "middle": 10.0, "ring": 12.0, "pinky": 20.0}    # the 01 joint
ACROSS_DEGREES = 45.0                                       # thumb_01, at Thumb Across 1
FIST_SHARE = {"thumb": 0.5, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0}     # of Fist, added to Curl
FIST_ACROSS = 0.5                                           # of Fist, added to Thumb Across
SPREAD_ALL_SHARE = {"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.5, "pinky": 1.0}

CURL_RANGE = (-0.25, 1.0)
SPREAD_RANGE = (-1.0, 1.0)
FIST_RANGE = (0.0, 1.0)
ACROSS_RANGE = (-0.5, 1.0)
LEAST_FIT = 0.7             # a joint whose frame has no axis nearer than this to its turn's (45°) is refused

# spread: the finger whose 01 joint a finger moves away from (the middle finger moves toward the index)
_AWAY_FROM = {"index": ("middle", 1.0), "middle": ("index", -1.0), "ring": ("middle", 1.0), "pinky": ("ring", 1.0)}


class FingerError(ValueError):
    """A hand the controls can't be put on: what is missing or wrong, said for the user."""


@dataclass(frozen=True)
class Slider:
    name: str                   # the custom property on the hand bone
    label: str
    low: float
    high: float
    description: str


@dataclass(frozen=True)
class Turn:
    joint: str                  # the joint it turns: "index_01_l"
    kind: str                   # "curl", "spread" or "across"
    axis: int                   # 0, 1, 2: the X, Y or Z axis of the joint's frame
    radians: float              # the turn, signed, when what the sliders give together is 1
    inputs: tuple               # ((slider name, share), ...): what the sliders give together is the sum
    low: float                  # ... held to this range
    high: float
    fit: float                  # how near the frame's axis is to the turn's own (1: the same)


def joint(base: str, side: str) -> str:
    """'index_01', 'l' -> 'index_01_l'."""
    return f"{base}_{side}"


def hand(side: str) -> str:
    return f"hand_{side}"


def segments(finger: str, side: str) -> list[str]:
    return [joint(f"{finger}_{s}", side) for s in SEGMENTS]


def sliders() -> list[Slider]:
    """The sliders of a hand, in the order the panel shows them: the hand's, then Curl and Spread per finger."""
    out = [Slider("fist", "Fist", *FIST_RANGE, "Curls every finger, and the thumb half way and across the palm"),
           Slider("spread_all", "Spread All", *SPREAD_RANGE, "Spreads the fingers apart (negative: together)"),
           Slider("thumb_across", "Thumb Across", *ACROSS_RANGE, "Turns the thumb across the palm")]
    for f in FINGERS:
        out.append(Slider(f"curl_{f}", f"{f.title()} Curl", *CURL_RANGE,
                          f"Curls the {f}: its three joints bend together, the last two a little less than the first "
                          f"(negative: bends it back)"))
        away = "the index" if f in ("thumb", "middle") else "the middle finger"
        toward = "toward" if f == "middle" else "away from"
        out.append(Slider(f"spread_{f}", f"{f.title()} Spread", *SPREAD_RANGE,
                          f"Turns the {f} {toward} {away}, in the plane of the palm"))
    return out


SLIDER_NAMES = tuple(s.name for s in sliders())


# ------------------------------------------------------------------------------------------------ the axes


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros(3)


def _frame(m) -> np.ndarray:
    """The rest frame of a joint, its axes of length 1 (a bone's matrix can carry a scale)."""
    r = np.asarray(m, np.float64)[:3, :3]
    return r / np.maximum(np.linalg.norm(r, axis=0), 1e-12)


def _nearest(frame: np.ndarray, axis: np.ndarray, degrees: float) -> tuple[int, float, float]:
    """(frame axis, signed radians, fit): the axis of the frame nearest to `axis` (a direction in the armature's
    space), and the turn of `degrees` about `axis` said about that one."""
    local = frame.T @ axis
    k = int(np.argmax(np.abs(local)))
    return k, math.copysign(math.radians(degrees), float(local[k])), float(abs(local[k]))


def plan(rest: dict, side: str) -> list[Turn]:
    """The turns the sliders of one hand make, in the order each joint takes them (for a joint: Thumb Across, then
    Spread, then Curl). Raises FingerError, naming what is wrong, when the hand hasn't the joints of a MetaHuman hand
    (hand, and 01 to 03 of each finger), its fingers aren't bent at rest so no curl can be told, or a joint's frame has
    no axis near the one it turns about."""
    need = [hand(side)] + [j for f in FINGERS for j in segments(f, side)]
    missing = [n for n in need if n not in rest]
    if missing:
        raise FingerError(f"the joints of a MetaHuman hand are missing ({', '.join(missing[:3])}"
                          f"{f' and {len(missing) - 3} more' if len(missing) > 3 else ''})")
    head = {n: np.asarray(m, np.float64)[:3, 3] for n, m in rest.items()}
    along = {f: _unit(head[joint(f'{f}_02', side)] - head[joint(f'{f}_01', side)]) for f in FINGERS}
    if any(not v.any() for v in along.values()):
        raise FingerError("two joints of a finger are at the same place")

    bend = {}
    for f in FINGERS:
        chain = ([joint(f"{f}_metacarpal", side)] if f != "thumb" else []) + segments(f, side)
        pts = [head[n] for n in chain if n in head]
        steps = [b - a for a, b in zip(pts, pts[1:])]
        size = max(float(np.linalg.norm(s)) for s in steps)
        b = sum((np.cross(a, c) for a, c in zip(steps, steps[1:])), np.zeros(3))
        bend[f] = _unit(b) if np.linalg.norm(b) > 1e-4 * size * size else None      # a straight finger: None
    known = [bend[f] for f in FINGERS if f != "thumb" and bend[f] is not None]
    if not known:
        raise FingerError("its fingers are straight at rest, so which way they curl can't be told")
    for f in FINGERS:
        if bend[f] is None:                         # as the others, across this finger
            guess = _unit(sum(known, np.zeros(3)))
            bend[f] = _unit(guess - along[f] * float(guess @ along[f]))
            if not bend[f].any():
                raise FingerError(f"which way the {f} curls can't be told")
    palm = _unit(sum((np.cross(bend[f], along[f]) for f in FINGERS if f != "thumb"), np.zeros(3)))
    if not palm.any():
        raise FingerError("which side the palm is on can't be told")

    def spread_axis(direction, finger):
        """The axis that turns the finger's first segment toward `direction`: a finger's across its curl axis, the
        thumb's in the plane of the palm."""
        if finger != "thumb":
            axis = _unit(np.cross(bend[finger], along[finger]))
            return axis if float(np.cross(axis, along[finger]) @ direction) >= 0 else -axis
        m = np.asarray(direction, np.float64)
        m = m - palm * float(m @ palm)
        m = m - along[finger] * float(m @ along[finger])
        return _unit(np.cross(along[finger], m))

    turns: list[Turn] = []

    def add(name, kind, axis, degrees, inputs, rng):
        if not np.asarray(axis).any():
            raise FingerError(f"which way {name} turns for {kind} can't be told")
        k, rad, fit = _nearest(_frame(rest[name]), axis, degrees)
        if fit < LEAST_FIT:
            raise FingerError(f"{name} has no axis near the one it turns about for {kind} (the joint frames aren't a "
                              f"MetaHuman hand's)")
        turns.append(Turn(name, kind, k, rad, tuple(inputs), *rng, fit))

    for f in FINGERS:
        first = joint(f"{f}_01", side)
        if f == "thumb":
            add(first, "across", np.cross(along[f], palm), ACROSS_DEGREES,
                (("thumb_across", 1.0), ("fist", FIST_ACROSS)), ACROSS_RANGE)
            away = head[joint("thumb_03", side)] - head[joint("index_01", side)]
        else:
            other, sign = _AWAY_FROM[f]
            away = sign * (head[first] - head[joint(f"{other}_01", side)])
        add(first, "spread", spread_axis(away, f), SPREAD_DEGREES[f],
            ((f"spread_{f}", 1.0), ("spread_all", SPREAD_ALL_SHARE[f])), SPREAD_RANGE)
        for name, degrees in zip(segments(f, side), CURL_DEGREES[f]):
            add(name, "curl", bend[f], degrees, ((f"curl_{f}", 1.0), ("fist", FIST_SHARE[f])), CURL_RANGE)
    order = {"across": 0, "spread": 1, "curl": 2}
    return sorted(turns, key=lambda t: (need.index(t.joint), order[t.kind]))


# ------------------------------------------------------------------------------------------------ the turns


def amount(turn: Turn, values: dict) -> float:
    """What the sliders give together for a turn (0 for a slider not in `values`), held to the turn's range."""
    return min(max(sum(float(values.get(name, 0.0)) * share for name, share in turn.inputs if share), turn.low),
               turn.high)


def angle(turn: Turn, values: dict) -> float:
    """The turn's angle in radians for these slider values."""
    return turn.radians * amount(turn, values)


def expression(turn: Turn) -> str:
    """A driver expression for the turn's angle: the sliders are its variables, by their names. Blender runs it
    without Python (a simple expression), so the controls work with the add-on off and scripts not allowed."""
    terms = [name if share == 1.0 else f"{share!r} * {name}" for name, share in turn.inputs if share]
    total = " + ".join(terms) if terms else "0.0"
    return f"{turn.radians!r} * min(max({total}, {turn.low!r}), {turn.high!r})"


def rotation(axis: int, radians: float) -> np.ndarray:
    """(3, 3) a turn about the X, Y or Z axis (0, 1, 2)."""
    c, s = math.cos(radians), math.sin(radians)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[j, i], m[i, j] = s, -s
    return m


def turned(base: np.ndarray, turns, values: dict) -> np.ndarray:
    """(3, 3) a joint's rotation `base` (its own, relative to rest) with its turns after it, in order."""
    out = np.asarray(base, np.float64).copy()
    for t in turns:
        out = out @ rotation(t.axis, angle(t, values))
    return out


def by_joint(turns) -> dict[str, list[Turn]]:
    out: dict[str, list[Turn]] = {}
    for t in turns:
        out.setdefault(t.joint, []).append(t)
    return out

"""Blink and Eye Life maths: when a face blinks and where its eyes dart, over a frame range, from a seed. No bpy: the
keys, the NLA track and the rig's use of them are in blender/eye_life.py and blender/rig.py.

Three channels come out, as keys (frame, value):
- blink: 0 (the lids where the animation has them) to 1 (closed). A blink closes fast, can hold a frame shut, then
  opens more slowly, quickly at first and then easing out (a key part way up). Blinks come at random intervals around
  the rate asked for (a gamma distribution, so they are neither regular nor bunched), some of them half blinks, some
  followed at once by a second blink (a double blink).
- look_x, look_y: degrees the eyes turn on top of the animation, + to the character's left and up. The eyes hold a
  point for a while, drifting slowly off it, then jump (a saccade, a frame or two) to the next point near the centre.

Every channel is 0 on the range's first and last frame, so a range joins the animation around it, and ranges keyed
one after another join each other. The randomness is Python's own (random.Random, Mersenne Twister), seeded from the
seed: a seed gives the same keys on every machine and in every Blender version. Blinks and eye movement have streams
of their own, so changing the eye movement doesn't move the blinks.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

# How the eyes move, per Eye Movement setting: seconds between jumps (mean, least), how far each jump lands from the
# centre (degrees: horizontal spread; vertical is VERTICAL of it), and the drift while holding a point (degrees)
EYE_MODES = {
    "SUBTLE": {"mean": 1.4, "least": 0.35, "spread": 1.2, "drift": 0.25},
    "LIVELY": {"mean": 0.7, "least": 0.2, "spread": 3.5, "drift": 0.4},
}
VERTICAL = 0.6                  # eyes move less up and down than sideways
REACH = 2.5                     # a jump lands within this many spreads of the centre
SACCADE = 0.035                 # seconds an eye jump takes (at least a frame)

# Blink timing, in seconds, and its shape
CLOSE = (0.07, 0.10)            # closing
HOLD = (0.0, 0.05)              # shut
OPEN = (0.15, 0.25)             # opening: always longer than closing
OPEN_MID = (0.35, 0.4)          # part way up the opening: this share of its time, the lids this share closed
SHAPE = 3.0                     # gamma shape of the intervals between blinks (their spread: 1 / sqrt(SHAPE))
LEAST_GAP = 0.6                 # seconds at least from one blink's start to the next
HALF_BLINK = 0.15               # share of blinks that don't close all the way
HALF_DEPTH = (0.55, 0.9)        # how far those close
DOUBLE = 0.12                   # share of blinks followed by a second one, with Double Blinks on
DOUBLE_GAP = (0.03, 0.12)       # seconds from the first blink's end to the second's start
AVOID = 0.4                     # seconds kept clear of a blink the animation already has
BUSY = 0.3                      # the animation's blink value from which its lids count as blinking

# Blinks on head turns
TURN_SPEED = 150.0              # degrees per second of head turn that set off a blink
TURN_REST = 1.0                 # seconds after one before the next can


@dataclass(frozen=True)
class Blink:
    """One blink, in whole frames: it starts closing at `start`, is shut from `start + close` to `start + close +
    hold`, and open again at `end`. `depth`: 1 closes the lids all the way. `double`: the second blink of a double."""
    start: int
    close: int
    hold: int
    open: int
    depth: float = 1.0
    double: bool = False
    turn: bool = False          # set off by a head turn

    @property
    def end(self) -> int:
        return self.start + self.close + self.hold + self.open


@dataclass(frozen=True)
class Fixation:
    """The eyes land on (x, y) degrees at `frame` and drift to (x + dx, y + dy) by the next jump."""
    frame: int
    x: float
    y: float
    dx: float = 0.0
    dy: float = 0.0


@dataclass
class Life:
    """What add() made: the blinks, the eye fixations, and the keys per channel."""
    blinks: list[Blink] = field(default_factory=list)
    fixations: list[Fixation] = field(default_factory=list)
    keys: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    dropped: int = 0            # blinks left out for the animation's own


def _rng(seed: int, stream: int) -> random.Random:
    return random.Random(int(seed) * 4 + stream)


def _frames(seconds: float, fps: float, least: int) -> int:
    return max(least, int(round(seconds * fps)))


def make_blink(rng: random.Random, start: int, fps: float, depth: float | None = None, **kw) -> Blink:
    """A blink starting at `start`, with a random natural shape: fast close, maybe a frame shut, slower open."""
    close = _frames(rng.uniform(*CLOSE), fps, 1)
    hold = _frames(rng.uniform(*HOLD), fps, 0)
    open_ = max(close + 1, _frames(rng.uniform(*OPEN), fps, 2))
    if depth is None:
        depth = rng.uniform(*HALF_DEPTH) if rng.random() < HALF_BLINK else 1.0
    return Blink(start, close, hold, open_, depth, **kw)


def blink_schedule(start: int, end: int, fps: float, per_minute: float, seed: int, doubles: bool = True,
                   rng: random.Random | None = None) -> list[Blink]:
    """Blinks over frames start-end, `per_minute` on average, each inside the range with a frame to spare at each
    end. Intervals (start to start) are gamma distributed around 60 / per_minute seconds, never under LEAST_GAP."""
    if per_minute <= 0 or end - start < 4:
        return []
    rng = rng or _rng(seed, 0)
    mean, least = 60.0 / per_minute, LEAST_GAP
    out: list[Blink] = []
    # the first blink comes part way into an interval, so a range doesn't always open with one
    t = start + rng.uniform(0.1, 1.0) * max(least, rng.gammavariate(SHAPE, mean / SHAPE)) * fps
    while True:
        s = int(round(t))
        b = make_blink(rng, max(s, start + 1), fps)
        if b.end > end - 1:
            break
        out.append(b)
        if doubles and rng.random() < DOUBLE:
            b2 = make_blink(rng, b.end + _frames(rng.uniform(*DOUBLE_GAP), fps, 1), fps,
                            depth=rng.uniform(0.8, 1.0), double=True)
            if b2.end <= end - 1:
                out.append(b2)
        t += max(least, rng.gammavariate(SHAPE, mean / SHAPE)) * fps
        t = max(t, out[-1].end + 1)
    return out


def busy_frames(values, start: int, threshold: float = BUSY) -> list[int]:
    """Frames (start + i) where the animation's own blink value `values[i]` is `threshold` or more."""
    return [start + i for i, v in enumerate(values) if v >= threshold]


def avoid(blinks: list[Blink], busy, fps: float, gap: float = AVOID) -> tuple[list[Blink], int]:
    """The blinks with none closer than `gap` seconds to a busy frame (one the animation already blinks on). A double
    blink's second half goes with its first. Returns the blinks kept and how many went."""
    busy = sorted(set(int(f) for f in busy))
    margin = gap * fps
    kept, dropped, first_gone = [], 0, False
    for b in blinks:
        if b.double and first_gone:
            dropped += 1
            continue
        lo, hi = b.start - margin, b.end + margin
        i = _bisect(busy, lo)
        clash = i < len(busy) and busy[i] <= hi
        first_gone = clash and not b.double
        if clash:
            dropped += 1
        else:
            kept.append(b)
    return kept, dropped


def _bisect(sorted_list, x) -> int:
    lo, hi = 0, len(sorted_list)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_list[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def turn_onsets(speeds, start: int, fps: float, threshold: float = TURN_SPEED, rest: float = TURN_REST) -> list[int]:
    """Frames where the head starts turning fast: `speeds[i]` (degrees per second at frame start + i) rises to
    `threshold`, at most one per `rest` seconds."""
    out, last = [], None
    above = False
    for i, v in enumerate(speeds):
        now = v >= threshold
        if now and not above and (last is None or i - last >= rest * fps):
            out.append(start + i)
            last = i
        above = now
    return out


def merge_turns(blinks: list[Blink], onsets, start: int, end: int, fps: float, seed: int) -> list[Blink]:
    """Add a blink at each head turn onset (starting a frame before it) and drop the random blinks too near one."""
    rng = _rng(seed, 2)
    forced = []
    for f in onsets:
        b = make_blink(rng, max(start + 1, int(f) - 1), fps, depth=1.0, turn=True)
        if b.end <= end - 1 and (not forced or b.start > forced[-1].end + 1):
            forced.append(b)
    if not forced:
        return blinks
    kept, _ = avoid(blinks, [f for b in forced for f in range(b.start, b.end + 1)], fps, gap=LEAST_GAP / 2)
    return sorted(kept + forced, key=lambda b: b.start)


def blink_keys(blinks: list[Blink], start: int, end: int) -> list[tuple[int, float]]:
    """The blink channel's keys: 0 at the range's ends and around each blink, `depth` while shut, and a key part way
    up the opening (the lids open fast at first, then ease out)."""
    keys: dict[int, float] = {start: 0.0, end: 0.0}
    for b in blinks:
        shut = b.start + b.close
        up = shut + b.hold
        keys[b.start] = 0.0
        keys[shut] = b.depth
        keys[up] = b.depth
        mid = up + int(round(OPEN_MID[0] * b.open))
        if up < mid < b.end:
            keys[mid] = b.depth * OPEN_MID[1]
        keys[b.end] = 0.0
    return sorted(keys.items())


def fixations(start: int, end: int, fps: float, mode: str, seed: int) -> list[Fixation]:
    """Where the eyes land over frames start-end: points around the centre, held for random times, with a slow drift.
    The first is the centre at `start`; the eyes are back at the centre at `end`."""
    m = EYE_MODES.get(mode)
    if m is None or end - start < 4:
        return []
    rng = _rng(seed, 1)
    jump = _frames(SACCADE, fps, 1)
    sx, sy = m["spread"], m["spread"] * VERTICAL

    def point(spread):
        return max(-REACH * spread, min(REACH * spread, rng.gauss(0.0, spread)))

    out = [Fixation(start, 0.0, 0.0, point(m["drift"]), point(m["drift"] * VERTICAL))]
    t = start + max(m["least"], rng.gammavariate(SHAPE, m["mean"] / SHAPE)) * fps
    while True:
        f = int(round(t))
        if f + jump > end - jump - max(1.0, m["least"] * fps):     # held a while before the jump back at `end`
            break
        out.append(Fixation(f + jump, point(sx), point(sy), point(m["drift"]), point(m["drift"] * VERTICAL)))
        t += max(m["least"], rng.gammavariate(SHAPE, m["mean"] / SHAPE)) * fps
    return out


def look_keys(fix: list[Fixation], start: int, end: int, fps: float) -> dict[str, list[tuple[int, float]]]:
    """look_x and look_y keys: each fixation held (drifting) until a frame or two before the next lands, then the
    jump; the last one jumps back to the centre by `end`."""
    if not fix:
        return {"look_x": [(start, 0.0), (end, 0.0)], "look_y": [(start, 0.0), (end, 0.0)]}
    jump = _frames(SACCADE, fps, 1)
    kx: dict[int, float] = {}
    ky: dict[int, float] = {}
    for i, fx in enumerate(fix):
        kx[fx.frame], ky[fx.frame] = fx.x, fx.y
        leave = (fix[i + 1].frame if i + 1 < len(fix) else end) - jump
        if leave > fx.frame:
            kx[leave], ky[leave] = fx.x + fx.dx, fx.y + fx.dy
    kx[end], ky[end] = 0.0, 0.0
    kx[start], ky[start] = 0.0, 0.0
    return {"look_x": sorted(kx.items()), "look_y": sorted(ky.items())}


def add(start: int, end: int, fps: float, per_minute: float = 15.0, eyes: str = "SUBTLE", seed: int = 0,
        doubles: bool = True, busy=(), turns=()) -> Life:
    """Blinks and eye movement over frames start-end at `fps`. `busy`: frames the animation already blinks on (kept
    clear, AVOID seconds each side); `turns`: head turn onset frames (each gets a blink). eyes: NONE, SUBTLE or
    LIVELY."""
    if end <= start:
        raise ValueError(f"The frame range ends ({end}) before it starts ({start})")
    if fps <= 0:
        raise ValueError("The frame rate must be above 0")
    blinks = blink_schedule(start, end, fps, per_minute, seed, doubles)
    blinks = merge_turns(blinks, turns, start, end, fps, seed)
    blinks, dropped = avoid(blinks, busy, fps)
    fix = fixations(start, end, fps, eyes, seed) if eyes != "NONE" else []
    keys = {"blink": blink_keys(blinks, start, end), **look_keys(fix, start, end, fps)}
    return Life(blinks, fix, keys, dropped)


# --------------------------------------------------------------------------- on the face's controls


def with_blink(value: float, amount: float, lo: float, hi: float) -> float:
    """A blink control (lo: eyes wide, hi: shut) with a blink of `amount` (0-1) on top: pulled toward shut, so a
    blink always closes the eyes whatever the animation has them at, and 0 leaves the control as it is."""
    amount = min(max(amount, 0.0), 1.0)
    return min(max(value + amount * (hi - value), lo), hi)


def with_look(value: float, offset: float, lo: float, hi: float) -> float:
    """An eye control with an offset on top, within its range."""
    return min(max(value + offset, lo), hi)


def angle_between(a, b) -> float:
    """Degrees between two rotations given as unit quaternions (w, x, y, z)."""
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))

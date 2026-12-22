"""Blink and Eye Life maths (core/eye_life.py), in plain Python: no Blender, no Epic data. The same seed gives the same
keys; blinks come at the rate asked for, at random intervals, never too close; each closes fast and opens slower;
eye jumps stay small; every channel is 0 at the range's ends; the animation's own blinks are kept clear; head turns
set off blinks; and the blink and look maths on a control stays in its range.

python tests/eye_life_core_test.py
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import eye_life as E  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


FPS = 24.0
HOUR = int(3600 * FPS)

# ----------------------------------------------------------------------------- the same seed, the same keys
a = E.add(1, 2400, FPS, 15, "SUBTLE", seed=7)
b = E.add(1, 2400, FPS, 15, "SUBTLE", seed=7)
c = E.add(1, 2400, FPS, 15, "SUBTLE", seed=8)
check("the same seed gives the same keys", a.keys == b.keys and a.blinks == b.blinks)
check("another seed gives other keys", a.keys["blink"] != c.keys["blink"] and a.keys["look_x"] != c.keys["look_x"])
d = E.add(1, 2400, FPS, 15, "LIVELY", seed=7)
check("the eye movement setting doesn't move the blinks", d.blinks == a.blinks)
pinned = E.add(1, 240, FPS, 15, "SUBTLE", seed=3)
check("seed 3 over 1-240 at 24 fps gives the blinks and eye jumps it always has (a change in the maths shows here)",
      [(x.start, x.close, x.hold, x.open, x.depth) for x in pinned.blinks] == [(69, 2, 0, 4, 1.0), (206, 2, 1, 4, 1.0)]
      and [(f.frame, round(f.x, 4)) for f in pinned.fixations] == [(1, 0.0), (49, 0.3414), (102, -0.8165),
                                                                   (172, 0.9601)],
      [(x.start, x.close, x.hold, x.open) for x in pinned.blinks])

# ----------------------------------------------------------------------------- blink intervals over an hour
for rate in (10.0, 15.0, 25.0):
    life = E.add(1, HOUR, FPS, rate, "NONE", seed=1, doubles=False)
    starts = [x.start for x in life.blinks]
    gaps = [(q - p) / FPS for p, q in zip(starts, starts[1:])]
    mean = statistics.mean(gaps)
    spread = statistics.pstdev(gaps) / mean
    check(f"{rate:g} blinks a minute: the intervals average 60/{rate:g} s (within 5%)",
          abs(mean - 60.0 / rate) < 0.05 * 60.0 / rate, f"{mean:.3f} s over {len(gaps)} intervals")
    check(f"{rate:g} a minute: the intervals vary (spread 0.35 to 0.75 of the mean), not a metronome",
          0.35 < spread < 0.75, f"{spread:.3f}")
    check(f"{rate:g} a minute: no two blinks start under {E.LEAST_GAP} s apart (to a frame)",
          min(gaps) >= E.LEAST_GAP - 1.0 / FPS, f"{min(gaps):.3f} s")

life = E.add(1, HOUR, FPS, 15, "NONE", seed=2)
firsts = [x for x in life.blinks if not x.double]
share = sum(x.double for x in life.blinks) / len(firsts)
check(f"Double Blinks on: about {E.DOUBLE:.0%} of blinks are doubled (within 3 points)",
      abs(share - E.DOUBLE) < 0.03, f"{share:.3f}")
check("Double Blinks off: none", not any(x.double for x in E.add(1, HOUR, FPS, 15, "NONE", seed=2,
                                                                     doubles=False).blinks))
ok_double = all(nxt.start > prev.end and (nxt.start - prev.end) / FPS <= E.DOUBLE_GAP[1] + 1.0 / FPS
                for prev, nxt in zip(life.blinks, life.blinks[1:]) if nxt.double)
check("a double blink's second blink starts right after the first ends", ok_double)

# ----------------------------------------------------------------------------- blink shape
for fps in (24.0, 30.0, 60.0):
    life = E.add(1, int(600 * fps), fps, 20, "NONE", seed=4)
    bl = life.blinks
    check(f"{fps:g} fps: every blink opens slower than it closes", all(x.open > x.close for x in bl))
    close = [x.close / fps for x in bl]
    opening = [x.open / fps for x in bl]
    check(f"{fps:g} fps: closing takes {E.CLOSE[0]}-{E.CLOSE[1]} s (to a frame)",
          all(E.CLOSE[0] - 1 / fps <= v <= E.CLOSE[1] + 1 / fps for v in close),
          f"{min(close):.3f}-{max(close):.3f}")
    check(f"{fps:g} fps: opening takes {E.OPEN[0]}-{E.OPEN[1]} s (to a frame)",
          all(E.OPEN[0] - 1 / fps <= v <= E.OPEN[1] + 1 / fps for v in opening),
          f"{min(opening):.3f}-{max(opening):.3f}")
    depths = [x.depth for x in bl if not x.double]
    half = sum(v < 1.0 for v in depths) / len(depths)
    check(f"{fps:g} fps: most blinks shut all the way, some ({E.HALF_BLINK:.0%}) only part way",
          0.05 < half < 0.3 and all(E.HALF_DEPTH[0] <= v <= 1.0 for v in depths), f"{half:.2f}")
    keys = dict(life.keys["blink"])
    peak_ok = all(keys[x.start + x.close] == x.depth and keys[x.start] == 0.0 and keys[x.end] == 0.0 for x in bl)
    check(f"{fps:g} fps: each blink keys 0 at its start, its depth when shut, 0 at its end", peak_ok)
    frames = [f for f, _ in life.keys["blink"]]
    check(f"{fps:g} fps: blink keys are on whole, rising frames", frames == sorted(set(frames))
          and all(isinstance(f, int) for f in frames))

one = E.make_blink(E._rng(0, 0), 10, 24.0, depth=1.0)
keys = dict(E.blink_keys([one], 1, 100))
mid = one.start + one.close + one.hold + int(round(E.OPEN_MID[0] * one.open))
check("the opening has a key part way up: the lids open fast, then ease out",
      mid in keys and abs(keys[mid] - E.OPEN_MID[1]) < 1e-9, sorted(keys.items()))

# ----------------------------------------------------------------------------- the range's ends
for mode in ("NONE", "SUBTLE", "LIVELY"):
    life = E.add(101, 400, FPS, 30, mode, seed=5)
    ends = all(ch[0] == (101, 0.0) and ch[-1] == (400, 0.0) for ch in life.keys.values())
    inside = all(101 <= f <= 400 for ch in life.keys.values() for f, _ in ch)
    check(f"{mode}: every channel is 0 on the range's first and last frame, and keyed only inside it", ends and inside)
    check(f"{mode}: blinks lie inside the range with a frame to spare",
          all(101 < x.start and x.end < 400 for x in life.blinks))
check("no blinks at 0 a minute", not E.add(1, 1000, FPS, 0, "NONE", seed=0).blinks)
check("a range too short for a blink gets none, but still its end keys",
      E.add(1, 4, FPS, 60, "LIVELY", seed=0).keys["blink"] == [(1, 0.0), (4, 0.0)])
try:
    E.add(10, 5, FPS)
    check("a range that ends before it starts is refused", False)
except ValueError:
    check("a range that ends before it starts is refused", True)

# ----------------------------------------------------------------------------- eye movement
for mode, m in E.EYE_MODES.items():
    life = E.add(1, HOUR // 4, FPS, 15, mode, seed=9)
    fx = life.fixations[1:]
    xs, ys = [f.x for f in fx], [f.y for f in fx]
    reach = E.REACH * m["spread"]
    check(f"{mode}: eye jumps land within {reach:g} degrees sideways and {reach * E.VERTICAL:g} up or down",
          max(map(abs, xs)) <= reach + 1e-9 and max(map(abs, ys)) <= reach * E.VERTICAL + 1e-9)
    sd = statistics.pstdev(xs)
    check(f"{mode}: they spread about {m['spread']} degrees sideways (within 15%)",
          abs(sd - m["spread"]) < 0.15 * m["spread"], f"{sd:.3f}")
    holds = [(q.frame - p.frame) / FPS for p, q in zip(fx, fx[1:])]
    check(f"{mode}: the eyes hold a point {m['mean']} s on average (within 10%), never under {m['least']} s",
          abs(statistics.mean(holds) - m["mean"]) < 0.1 * m["mean"] and min(holds) >= m["least"] - 1 / FPS,
          f"{statistics.mean(holds):.3f} s, least {min(holds):.3f}")
    drift = max(max(abs(f.dx), abs(f.dy)) for f in fx)
    check(f"{mode}: drift while holding stays within {E.REACH * m['drift']:g} degrees",
          drift <= E.REACH * m["drift"] + 1e-9)
    kx = life.keys["look_x"]
    jump = E._frames(E.SACCADE, FPS, 1)
    landed = dict(kx)
    check(f"{mode}: each jump takes {jump} frame(s): held until then, landed after",
          all(landed.get(f.frame - jump) is not None and landed[f.frame] == f.x for f in fx))
lively, subtle = E.add(1, HOUR // 4, FPS, 15, "LIVELY", seed=9), E.add(1, HOUR // 4, FPS, 15, "SUBTLE", seed=9)
check("Lively makes more and bigger jumps than Subtle", len(lively.fixations) > 1.5 * len(subtle.fixations)
      and statistics.pstdev(f.x for f in lively.fixations) > 2 * statistics.pstdev(f.x for f in subtle.fixations))
none = E.add(1, 1000, FPS, 15, "NONE", seed=9)
check("Eye Movement None: the look channels are 0 throughout",
      none.keys["look_x"] == [(1, 0.0), (1000, 0.0)] and none.keys["look_y"] == [(1, 0.0), (1000, 0.0)])

# ----------------------------------------------------------------------------- the animation's own blinks
base = E.add(1, 2400, FPS, 20, "NONE", seed=11)
target = base.blinks[3]
own = list(range(target.start + 1, target.start + 4))     # the animation blinks there
kept = E.add(1, 2400, FPS, 20, "NONE", seed=11, busy=own)
margin = E.AVOID * FPS
check("a blink near one the animation already has is left out", target not in kept.blinks and kept.dropped >= 1)
check("the others stay", all(x in kept.blinks for x in base.blinks
                             if x.end + margin < own[0] or x.start - margin > own[-1]))
check("none are kept within the gap around the animation's blink",
      all(x.end + margin < own[0] or x.start - margin > own[-1] for x in kept.blinks))
values = [0.0] * 10 + [0.5, 1.0, 0.2] + [0.0] * 5
check("busy frames are those the animation's blink reaches 0.3 on", E.busy_frames(values, 100) == [110, 111])
firsts = [x for x in base.blinks if not x.double]
pair = next((i for i, x in enumerate(base.blinks[:-1]) if base.blinks[i + 1].double), None)
if pair is not None:
    first = base.blinks[pair]
    left, _ = E.avoid(base.blinks, [first.start], FPS)
    check("a double blink's second half goes with its first", base.blinks[pair + 1] not in left)

# ----------------------------------------------------------------------------- head turns
speeds = [0.0] * 50 + [200.0] * 5 + [0.0] * 10 + [300.0] * 3 + [0.0] * 40 + [180.0] * 2 + [0.0] * 30
on = E.turn_onsets(speeds, 1, FPS)
check("a blink cue where the head starts a fast turn, not again within a second", on == [51, 109], on)
life = E.add(1, len(speeds), FPS, 0, "NONE", seed=0, turns=on)
check("each head turn gets a blink, starting a frame before it",
      [x.start for x in life.blinks] == [50, 108] and all(x.turn and x.depth == 1.0 for x in life.blinks))
life = E.add(1, 2000, FPS, 30, "NONE", seed=12, turns=[500])
near = [x for x in life.blinks if not x.turn and abs(x.start - 499) < E.LEAST_GAP / 2 * FPS]
check("random blinks too near a head-turn blink are left out", any(x.turn for x in life.blinks) and not near)

# ----------------------------------------------------------------------------- on the face's controls
check("a blink of 0 leaves the control as it is", E.with_blink(-0.4, 0.0, -1, 1) == -0.4)
check("a full blink shuts the eye wherever it was (even wide open)", E.with_blink(-1.0, 1.0, -1, 1) == 1.0)
check("a half blink goes half way to shut", abs(E.with_blink(0.0, 0.5, -1, 1) - 0.5) < 1e-9)
check("a blink stays within the control's range", E.with_blink(0.9, 3.0, -1, 1) == 1.0
      and E.with_blink(0.2, -1.0, -1, 1) == 0.2)
check("a look offset adds, within the control's range", E.with_look(0.5, 0.2, -1, 1) == 0.7
      and E.with_look(0.95, 0.2, -1, 1) == 1.0 and E.with_look(-0.95, -0.2, -1, 1) == -1.0)
check("the angle between two rotations, in degrees",
      abs(E.angle_between((1, 0, 0, 0), (0.7071068, 0, 0, 0.7071068)) - 90.0) < 1e-4
      and E.angle_between((1, 0, 0, 0), (-1, 0, 0, 0)) < 1e-6)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

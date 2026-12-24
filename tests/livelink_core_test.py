"""Live Link Face Import maths (core/livelink.py), in plain Python: no Blender, no Epic data. Synthetic recordings made
here, in the layout of the app's CSV files (header, then Timecode,BlendShapeCount and 61 values per line).

python tests/livelink_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import livelink as L  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def timecode(seconds: float, rate: int, start=(10, 0, 0, 0)) -> str:
    """A Live Link Face timecode, `seconds` after `start` (h, m, s, frame): HH:MM:SS:FF.fff."""
    h, m, s, f = start
    total = ((h * 60 + m) * 60 + s) * rate + f + seconds * rate
    frames, sub = int(np.floor(total + 1e-9)), total - np.floor(total + 1e-9)
    ff, secs = frames % rate, frames // rate
    return f"{(secs // 3600) % 24:02d}:{(secs // 60) % 60:02d}:{secs % 60:02d}:{ff:02d}.{int(round(sub * 1000)):03d}"


def recording(times, values=None, rate=60, start=(10, 0, 0, 0), extra=()) -> str:
    """CSV text: one line per time; `values` gives a column's value per line (a function of the time)."""
    values = values or {}
    lines = [",".join(("Timecode", "BlendShapeCount") + L.COLUMNS)]
    for t in times:
        row = [timecode(t, rate, start), "61"] + [f"{values[n](t) if n in values else 0.0:.10f}" for n in L.COLUMNS]
        lines.append(",".join(row))
    return "\n".join([*lines, *extra]) + "\n"


# --- the file's columns: the 52 ARKit names, then the head and the eyes
check("52 ARKit names, 61 values a line", len(L.ARKIT_NAMES) == 52 and len(set(L.ARKIT_NAMES)) == 52
      and len(L.COLUMNS) == 61)
check("timecode HH:MM:SS:FF.fff read", L.parse_timecode("13:13:04:31.652") == (13, 13, 4, 31, 0.652)
      and L.parse_timecode("00:00:01:05") == (0, 0, 1, 5, 0.0) and L.parse_timecode("01:02:03;04.5")[3:] == (4, 0.5))
bad = []
for text in ("13:13:04", "aa:00:00:00", "00:61:00:00", "00:00:00:01.x"):
    try:
        L.parse_timecode(text)
    except ValueError:
        bad.append(text)
check("a malformed timecode is refused", len(bad) == 4, ", ".join(bad))
check("timecode rate: the lowest usual rate above the highest frame",
      [L.guess_timecode_rate(f) for f in (23, 24, 29, 49, 59)] == [24, 25, 30, 50, 60])

# --- a 30 samples/s take on a 60 fps timecode (as the app's), over midnight, with a dropped sample, a repeated
# line, a line cut short and junk at the end
step = 1 / 30
times = [i * step for i in range(31)]
dropped = times.pop(10)                          # a dropped sample
text = recording(times, {"JawOpen": lambda t: t, "HeadYaw": lambda t: 0.5 * t}, rate=60, start=(23, 59, 59, 30))
lines = text.splitlines()
lines.insert(5, lines[4])                       # a line repeated
lines.insert(8, lines[7].split(",", 1)[0] + ",61")   # a line cut short: the timecode alone
lines.append("not,a,sample")
take = L.read_take("\n".join(lines) + "\n")
check("60 fps timecode guessed, 30 samples a second", take.timecode_rate == 60 and abs(take.sample_rate - 30) < 1e-6,
      f"{take.timecode_rate} fps, {take.sample_rate:.3f}/s")
check("over midnight: times go on rising from 0", take.times[0] == 0 and np.all(np.diff(take.times) > 0)
      and abs(take.duration - 1.0) < 1e-6, f"{take.duration:.4f} s")
check("the dropped sample is counted, as one gap", take.dropped == 1 and take.gaps == 1
      and abs(take.longest_gap - 2 * step) < 1e-6, f"{take.dropped} dropped, {take.gaps} gaps")
check("a repeated line and two unreadable ones are left out", take.reordered == 1 and take.skipped == 2
      and len(take.times) == 30, f"{take.reordered} repeated, {take.skipped} skipped, {len(take.times)} samples")
check("the first sample's timecode kept", take.start == "23:59:59:30.000", take.start)
check("no ARKit column missing", take.missing == [])

for fps in (24.0, 30.0, 25.0, 60.0):
    v = L.resample(take, fps)
    n = L.frame_count(take, fps)
    want = np.arange(n) / fps
    check(f"resampled to {fps:g} fps: one value per frame, the gap filled in straight",
          n == int(fps) + 1 and len(v["JawOpen"]) == n and np.allclose(v["JawOpen"], want, atol=1e-6)
          and np.allclose(v["HeadYaw"], 0.5 * want, atol=1e-6), f"{n} frames")

# a 60 samples/s take on a 60 fps timecode, and a 30 fps timecode, give the same frames
t60 = L.read_take(recording([i / 60 for i in range(61)], {"JawOpen": lambda t: t}, rate=60))
t30 = L.read_take(recording([i / 30 for i in range(31)], {"JawOpen": lambda t: t}, rate=30))
check("60 samples a second read", abs(t60.sample_rate - 60) < 1e-6 and t60.dropped == 0, f"{t60.sample_rate:.2f}/s")
check("30 fps timecode guessed from frames under 30", t30.timecode_rate == 30 and abs(t30.sample_rate - 30) < 1e-6)
check("both fill the same frames with the same values",
      np.allclose(L.resample(t60, 24)["JawOpen"], L.resample(t30, 24)["JawOpen"], atol=1e-6))
check("a timecode rate given is used", L.read_take(recording([0, 0.5], rate=30), 60).duration == 0.25)


def refused(source, rate=0):
    try:
        L.read_take(source, rate)
    except L.LiveLinkError as exc:
        return str(exc)
    return ""


check("frames above the timecode rate given: refused", "Timecode Rate" in refused(recording([0, 0.9], rate=60), 30))
check("not a recording: refused", "Timecode" in refused("a,b\n1,2\n"))
check("no ARKit column: refused", "ARKit" in refused("Timecode,Other\n00:00:00:00.000,1\n"))
check("no sample: refused", "no samples" in refused(recording([])))
check("a missing file: refused", "Can't read" in refused(Path(__file__).parent / "no_such_take.csv"))
short = "Timecode,BlendShapeCount,JawOpen\n00:00:00:00.000,1,0.5\n00:00:00:01.000,1,0.7\n"
st = L.read_take(short)
check("a file with some columns only: the rest read as 0 and listed", len(st.missing) == 51
      and "EyeBlinkLeft" in st.missing and np.all(st.values["EyeBlinkLeft"] == 0) and st.values["JawOpen"][1] == 0.7)


def reading(source, rate=0):
    """(the take, "") or (None, why not): a LiveLinkError's message, or any other error with its type (a traceback
    for the user)."""
    try:
        return L.read_take(source, rate), ""
    except L.LiveLinkError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


# --- a file damaged by hand, or not a take at all: read around the damage, or refused with a message
def with_quote(text, row=6):
    """The recording with a stray quote at the start of a field of line `row`."""
    rows = text.splitlines()
    rows[row] = rows[row].replace(",61,", ',"61,', 1)
    return "\n".join(rows) + "\n"


whole = recording([i / 60 for i in range(2400)], {"JawOpen": lambda t: t / 40})
dt, msg = reading(with_quote(whole))
check("a stray quote in a 40 s take: its line is left out, the others are read",
      dt is not None and dt.skipped == 1 and len(dt.times) == 2399 and dt.dropped == 1
      and abs(dt.values["JawOpen"][-1] - 2399 / 60 / 40) < 1e-6,
      msg or f"{dt.skipped} skipped, {len(dt.times)} samples")
dt, msg = reading(with_quote(recording([i / 60 for i in range(61)], {"JawOpen": lambda t: t})))
check("a stray quote in a short take doesn't take the lines after it with it",
      dt is not None and dt.skipped == 1 and len(dt.times) == 60 and abs(dt.duration - 1.0) < 1e-6,
      msg or f"{dt.skipped} skipped, {len(dt.times)} samples, {dt.duration:.3f} s")
dt, msg = reading("x" * 200000 + "\n")
check("a wrong file with one very long line: refused as not a recording", dt is None
      and msg.startswith("Not a Live Link Face recording"), msg[:90])
rows = whole.splitlines()
rows.insert(3, "junk" * 50000)
dt, msg = reading("\n".join(rows) + "\n")
check("a very long line inside a take is left out", dt is not None and dt.skipped == 1 and len(dt.times) == 2400,
      msg[:90])

# --- a take that stays within one second shows no frame number known to be a second's last: on Auto the app's own
# 60 fps is taken, and the take says so
s60, msg = reading(recording([i / 60 for i in range(20)], rate=60))            # frames 0 to 19
check("a take within one second, 60 samples a second: 60 fps timecode, said to be assumed",
      s60 is not None and s60.timecode_rate == 60 and s60.rate_assumed and abs(s60.duration - 19 / 60) < 1e-6
      and abs(s60.sample_rate - 60) < 1e-6, msg or f"{s60.timecode_rate} fps, {s60.duration:.3f} s")
s30, msg = reading(recording([i / 30 for i in range(15)], rate=60))            # frames 0, 2, ... 28
check("a take within one second, 30 samples a second: 60 fps timecode, said to be assumed",
      s30 is not None and s30.timecode_rate == 60 and s30.rate_assumed and abs(s30.duration - 14 / 30) < 1e-6
      and abs(s30.sample_rate - 30) < 1e-6, msg or f"{s30.timecode_rate} fps, {s30.duration:.3f} s")
late = L.read_take(recording([i / 60 for i in range(10)], rate=60, start=(10, 0, 0, 50)))     # frames 50 to 59
given = L.read_take(recording([i / 30 for i in range(15)], rate=30), 30)
check("not assumed: a take that passes a second, frames that only a 60 fps timecode has, a rate given",
      not take.rate_assumed and not t30.rate_assumed and late.timecode_rate == 60 and not late.rate_assumed
      and given.timecode_rate == 30 and not given.rate_assumed)

# --- the table: our own, every ARKit name, both sides
m = L.MAPPING
check("every ARKit name is mapped", set(m) == set(L.ARKIT_NAMES))
check("one to one where the names match", m["EyeBlinkLeft"] == {"eyeBlinkL": 1.0} and m["JawOpen"] == {"jawOpen": 1.0}
      and m["EyeBlinkRight"] == {"eyeBlinkR": 1.0})
check("a smile is a corner pull and a little cheek raise", m["MouthSmileRight"] == {"mouthCornerPullR": 1.0,
                                                                                     "eyeCheekRaiseR": 0.25})
check("the eyes look in toward the nose", m["EyeLookInLeft"] == {"eyeLookRightL": 1.0}
      and m["EyeLookInRight"] == {"eyeLookLeftR": 1.0} and m["EyeLookOutRight"] == {"eyeLookRightR": 1.0})
check("lip corners go to their side", m["MouthClose"].keys() == {"mouthLipsTogetherUL", "mouthLipsTogetherUR",
                                                                 "mouthLipsTogetherDL", "mouthLipsTogetherDR"})
pairs = [(n, n[:-4] + "Right") for n in m if n.endswith("Left") and n not in ("MouthLeft", "JawLeft")]
check("each Left name has a Right twin on the other side",
      all(len(m[a]) == len(m[b]) and sorted(m[a].values()) == sorted(m[b].values()) for a, b in pairs)
      and m["JawRight"] == {"jawRight": 1.0} and m["MouthLeft"] == {"mouthLeft": 1.0}, f"{len(pairs)} pairs")
check("regions", [L.region(r) for r in ("browDownL", "eyeBlinkL", "eyeLookUpL", "jawOpen", "mouthFunnelUL",
                                        "noseWrinkleL", "tongueOut")]
      == ["brows", "eyes", None, "jaw", "mouth", "mouth", "mouth"])

# --- ARKit values to raw controls
n = 3
vals = {name: np.zeros(n) for name in L.COLUMNS}
vals["MouthSmileLeft"] = np.array([0.0, 0.4, 1.0])
vals["CheekSquintLeft"] = np.array([0.0, 0.4, 1.0])
vals["EyeLookUpLeft"] = np.array([0.0, 0.5, 1.0])
vals["EyeBlinkLeft"] = np.array([0.0, 0.5, 1.0])
vals["BrowInnerUp"] = np.array([0.0, 0.5, 0.8])
raw = L.to_raw(vals)
check("every control the table names gets a curve", set(raw) == {r for t in m.values() for r in t}, f"{len(raw)}")
check("values add up, and stay within 0..1", np.allclose(raw["eyeCheekRaiseL"], [0.0, 0.5, 1.0])
      and np.allclose(raw["mouthCornerPullL"], [0.0, 0.4, 1.0]) and np.allclose(raw["browRaiseInR"], [0, 0.5, 0.8]))
raw = L.to_raw(vals, eyes=False, strengths={"eyes": 0.5, "brows": 2.0, "mouth": 0.0})
check("Eyes off leaves out where the eyes look", not any(r.startswith("eyeLook") for r in raw))
check("strength per region", np.allclose(raw["eyeBlinkL"], [0, 0.25, 0.5]) and np.allclose(raw["browRaiseInL"],
                                                                                            [0, 1.0, 1.0])
      and np.allclose(raw["mouthCornerPullL"], 0) and np.allclose(raw["eyeCheekRaiseL"], [0, 0.25, 0.625]))
raw = L.to_raw(vals, strengths={"eyes": 0.0})
check("the eyes' strength doesn't change where they look", np.allclose(raw["eyeLookUpL"], [0, 0.5, 1.0]))
check("a table of one's own", L.to_raw(vals, {"JawOpen": {"jawOpen": 0.5}}).keys() == {"jawOpen"})

# --- Neutral, Smooth, Mirror
vals = {"JawOpen": np.array([0.2, 0.6, 1.0, 0.1]), "HeadYaw": np.array([0.1, 0.3, 0.1, 0.1])}
nv = L.neutralise(vals, 0)
check("Neutral: the rest value counts as 0, 1 stays 1, below rest is 0",
      np.allclose(nv["JawOpen"], [0, 0.5, 1.0, 0]) and np.allclose(nv["HeadYaw"], [0, 0.2, 0, 0]))
sv = L.smooth({"a": np.array([0, 0, 0, 3.0, 0, 0, 0]), "b": np.ones(7)}, 1)
check("Smooth: a spike spreads out, the length and a steady value stay",
      np.allclose(sv["a"], [0, 0, 1, 1, 1, 0, 0]) and np.allclose(sv["b"], 1) and L.smooth(vals, 0) is vals)
mv = L.mirror({"EyeBlinkLeft": np.array([1.0]), "EyeBlinkRight": np.array([0.0]), "MouthLeft": np.array([0.3]),
               "HeadYaw": np.array([0.2]), "HeadPitch": np.array([0.1]), "HeadRoll": np.array([0.4]),
               "LeftEyeYaw": np.array([0.5])})
check("Mirror swaps the sides and turns yaw and roll the other way",
      mv["EyeBlinkRight"][0] == 1 and mv["EyeBlinkLeft"][0] == 0 and mv["MouthRight"][0] == 0.3
      and mv["HeadYaw"][0] == -0.2 and mv["HeadPitch"][0] == 0.1 and mv["HeadRoll"][0] == -0.4
      and mv["RightEyeYaw"][0] == -0.5)

# --- the head turn, in Blender's character axes: x the face's left, y back, z up; the face looks along -y
front, up = np.array([0, -1.0, 0]), np.array([0, 0, 1.0])
r = L.head_turn([0.5], [0.0], [0.0])[0]
check("a positive yaw turns the face to its right", (r @ front)[0] < -0.4 and abs(np.linalg.det(r) - 1) < 1e-9)
r = L.head_turn([0.0], [0.5], [0.0])[0]
check("a positive pitch turns it down", (r @ front)[2] < -0.4)
r = L.head_turn([0.0], [0.0], [0.5])[0]
check("a positive roll tilts it to its left", (r @ up)[0] > 0.4)
vals = {"HeadYaw": np.array([0.0, 0.3]), "HeadPitch": np.array([0.0, -0.2]), "HeadRoll": np.array([0.0, 0.1])}
eye = np.eye(3)
turns = L.bone_turns(vals, {"neck_01": eye, "neck_02": eye, "head": eye})
whole = turns["neck_01"][1] @ turns["neck_02"][1] @ turns["head"][1]
want = L.head_turn([0.3], [-0.2], [0.1])[0]
check("the shares of the neck and head bones add up to the whole turn", np.abs(whole - want).max() < 1e-9
      and np.allclose(turns["head"][0], eye), f"off by {np.abs(whole - want).max():.4f}")
rest = L._axis("x", np.array(np.pi / 2))         # a bone lying along the armature's axes turned 90 degrees
one = L.bone_turns(vals, {"head": rest})
check("a bone's turn is in its own axes, from its rest", set(one) == {"head"}
      and np.allclose(rest @ one["head"][1] @ rest.T, L._part(L.head_turn([0.3], [-0.2], [0.1]), 0.5)[0])
      and np.allclose(L._part(L.head_turn([0.3], [0], [0]), 0.5), L.head_turn([0.15], [0], [0])))
check("the shares make the whole turn", abs(sum(s for _, s in L.HEAD_SHARE) - 1.0) < 1e-9)

# --- the table as a file
text = L.dump_mapping()
check("the table goes to JSON and back", L.load_mapping(text) == L.MAPPING)
check("a bare table loads too", L.load_mapping('{"JawOpen": {"jawOpen": 0.8}}') == {"JawOpen": {"jawOpen": 0.8}})
errors = []
for t in ('{"JawOpen": 1}', '{"Smile": {"mouthCornerPullL": 1}}', "{not json", '{"JawOpen": {"jawOpen": true}}', "{}"):
    try:
        L.load_mapping(t)
    except L.LiveLinkError as exc:
        errors.append(str(exc))
check("a table that isn't one is refused, with why", len(errors) == 5 and "Smile" in errors[1], "; ".join(errors))

print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

"""Lip Sync Import maths and file reading (core/lipsync.py), in plain Python: no Blender, no Epic data. The lip sync
files are small ones made here, in each tool's documented format.

python tests/lipsync_core_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import lipsync as L  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def raises(fn, *args, contains=""):
    try:
        fn(*args)
    except L.LipSyncError as exc:
        return contains in str(exc), str(exc)
    except Exception as exc:                    # a traceback for the user: never the right answer
        return False, f"{type(exc).__name__}: {exc}"
    return False, "no error"


def attempt(fn, *args):
    """(what it gives, "") or (None, why not): a LipSyncError's message, or any other error with its type."""
    try:
        return fn(*args), ""
    except L.LipSyncError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def cues(track):
    return [(round(c.start, 4), c.name) for c in track.cues]


EXPECT = [(0.0, "X"), (0.05, "D"), (0.27, "C"), (0.31, "B"), (0.43, "X")]

# --- Rhubarb's three formats (README "Output formats"): the same cues each way
tsv = "0.00\tX\n0.05\tD\n0.27\tC\n0.31\tB\n0.43\tX\n0.47\tX\n"
t = L.parse(tsv)
check("TSV: a cue per line, the closing X at the end too", cues(t) == EXPECT + [(0.47, "X")]
      and t.kind == "Rhubarb TSV", str(cues(t)))
check("TSV: the shapes the file names", t.names == ["B", "C", "D", "X"], str(t.names))
js = json.dumps({"metadata": {"soundFile": "C:\\Users\\someone\\hi.wav", "duration": 0.47},
                 "mouthCues": [{"start": s, "end": e, "value": v} for (s, v), e in
                               zip(EXPECT, [0.05, 0.27, 0.31, 0.43, 0.47])]}, indent=2)
t = L.parse(js)
check("JSON: cues, the sound file it names and the duration", cues(t) == EXPECT and t.kind == "Rhubarb JSON"
      and t.sound.endswith("hi.wav") and t.duration == 0.47, f"{cues(t)} {t.sound} {t.duration}")
xml = ('<?xml version="1.0" encoding="utf-8"?>\n<rhubarbResult>\n  <metadata>\n    <soundFile>C:\\a\\hi.wav</soundFile>\n'
       '    <duration>0.47</duration>\n  </metadata>\n  <mouthCues>\n'
       + "".join(f'    <mouthCue start="{s:.2f}" end="{e:.2f}">{v}</mouthCue>\n'
                 for (s, v), e in zip(EXPECT, [0.05, 0.27, 0.31, 0.43, 0.47]))
       + "  </mouthCues>\n</rhubarbResult>\n")
t = L.parse(xml)
check("XML: cues, sound file and duration", cues(t) == EXPECT and t.kind == "Rhubarb XML" and t.sound == "C:\\a\\hi.wav"
      and t.duration == 0.47, f"{cues(t)} {t.sound!r}")
t = L.parse("\ufeff" + tsv.replace("\t", "   "))
check("TSV with a byte order mark and spaces for tabs", cues(t)[:5] == EXPECT)

# --- Moho switch files: Rhubarb's DatExporter (1 + frame, at --datFrameRate) and Papagayo's export (start + 1)
dat = "MohoSwitch1\n1 X\n2 D\n7 C\n8 B\n11 X\n"
t = L.parse(dat, ".dat", 24.0)
check("switch file: frame 1 is 0 s, at the file's rate", cues(t) == [(0.0, "X"), (round(1 / 24, 4), "D"),
                                                                     (0.25, "C"), (round(7 / 24, 4), "B"),
                                                                     (round(10 / 24, 4), "X")], str(cues(t)))
t = L.parse(dat, ".dat", 30.0)
check("switch file at 30 fps", abs(t.cues[2].start - 6 / 30) < 1e-9)
pap = "MohoSwitch1\n1 rest\n5 MBP\n7 AI\n10 rest\n11 rest\n11 E\n14 rest\n"
t = L.parse(pap, ".dat", 24.0)
check("Papagayo: of two lines on one frame the later counts", [c.name for c in t.cues] == ["rest", "MBP", "AI", "rest",
                                                                                          "E", "rest"], str(cues(t)))
check("a switch file is found by its first line, whatever its name", L.parse(pap, ".txt").kind == "Moho switch file")

# --- refused, with a message that says what is wrong
for label, args, part in (
        ("an empty file", ("",), "no mouth cues"),
        ("a time that isn't a number", ("0.00\tX\nabc\tB\n",), "isn't a number"),
        ("a line without a shape", ("0.00\n",), "isn't '<seconds> <mouth shape>'"),
        ("a negative time", ("-1\tX\n",), "0 or more"),
        ("JSON that isn't Rhubarb's", ('{"cues": []}',), "mouthCues"),
        ("broken JSON", ('{"mouthCues": [',), "Not a JSON file"),
        ("XML that isn't Rhubarb's", ("<svg></svg>",), "rhubarbResult"),
        ("a .dat without MohoSwitch1", ("1 X\n", ".dat"), "MohoSwitch1"),
        ("a switch file without shapes", ("MohoSwitch1\n", ".dat"), "no mouth shapes")):
    ok, msg = raises(L.parse, *args, contains=part)
    check(f"refused: {label}", ok, msg)
ok, msg = raises(L.parse_dat, dat, 0.0, contains="above 0")
check("refused: a switch file rate of 0", ok, msg)

# --- the built-in table
tbl = L.load_table()
check("built-in table: ten Preston Blair shapes, rest empty",
      sorted(tbl.shapes) == sorted(["AI", "E", "O", "U", "etc", "L", "WQ", "MBP", "FV", "rest"])
      and tbl.shapes["rest"] == {}, str(sorted(tbl.shapes)))
check("built-in table: Rhubarb's letters as Rhubarb's README maps them to Preston Blair",
      {k: v for k, v in tbl.sets["Rhubarb"].items() if k != "rest"} ==
      {"A": "MBP", "B": "etc", "C": "E", "D": "AI", "E": "O", "F": "U", "G": "FV", "H": "L", "X": "rest"})
check("built-in table: Preston Blair, Fleming-Dobbs and CMU 39 sets",
      set(tbl.sets) == {"Rhubarb", "Preston Blair", "Fleming-Dobbs", "CMU 39"}
      and len(tbl.sets["CMU 39"]) == 41 and len(tbl.sets["Fleming-Dobbs"]) == 11)
ctrls = tbl.controls()
check("built-in table: mouth, jaw and tongue controls only, within 0..1",
      all(L.is_mouth_control(c) and c.startswith("CTRL_") for c in ctrls)
      and all(0 <= v <= 1 for p in tbl.shapes.values() for v in p.values()), f"{len(ctrls)} controls")
check("built-in table: left and right alike", all(p.get(c) == p.get(c.replace("_L_", "_R_")) for p in tbl.shapes.values()
                                                  for c in p if "_L_" in c))
check("the jaw opens most for AI, then E, L and O; MBP keeps it shut",
      tbl.shapes["AI"]["CTRL_C_jaw.ty"] > tbl.shapes["E"]["CTRL_C_jaw.ty"] > tbl.shapes["etc"]["CTRL_C_jaw.ty"]
      and "CTRL_C_jaw.ty" not in tbl.shapes["MBP"] and tbl.shapes["L"]["CTRL_C_tongue_tipMove.ty"] > 0)
again = L.table_from_dict(json.loads(L.dump_table(tbl)))
check("table: written and read back the same", again.shapes == tbl.shapes and again.sets == tbl.sets
      and again.labels == tbl.labels)
new = L.set_shape(tbl, "AI", {"CTRL_C_jaw.ty": 0.7, "CTRL_L_mouth_stretch.ty": 0.00001})
check("Store Shape: the pose replaces the shape, values near 0 left out", new.shapes["AI"] == {"CTRL_C_jaw.ty": 0.7}
      and tbl.shapes["AI"]["CTRL_C_jaw.ty"] == 0.55)
for label, data, part in (
        ("no shapes", {"sets": {}}, "no \"shapes\""),
        ("another format", {"format": "x", "shapes": {"a": {}}}, "format"),
        ("a newer version", {"version": 9, "shapes": {"a": {}}}, "update the add-on"),
        ("a value that isn't a number", {"shapes": {"a": {"controls": {"CTRL_C_jaw.ty": "wide"}}}}, "not a number"),
        ("a set naming a missing shape", {"shapes": {"a": {}}, "sets": {"S": {"X": "b"}}}, "don't have"),
        # a file edited by hand: each slip is said, none is a traceback (the panel's list reads the file on a redraw)
        ("a value too large to be a number", {"shapes": {"a": {"controls": {"CTRL_C_jaw.ty": 10 ** 400}}}},
         "not a number"),
        ("a version that isn't a number", {"version": "1.0", "shapes": {"a": {}}}, "version is '1.0'"),
        ("a version left empty", {"version": None, "shapes": {"a": {}}}, "version is None"),
        ("sets that aren't a table", {"shapes": {"a": {}}, "sets": ["S"]}, "\"sets\""),
        ("a set name whose shape is a list", {"shapes": {"a": {}}, "sets": {"S": {"X": ["a"]}}},
         "not a shape's name")):
    ok, msg = raises(L.table_from_dict, data, contains=part)
    check(f"table refused: {label}", ok, msg)
check("table: a version written as 1.0 reads", attempt(L.table_from_dict, {"version": 1.0, "shapes": {"a": {}}})[0]
      is not None)
with tempfile.TemporaryDirectory() as tmp:
    bad = Path(tmp) / "bad.json"
    bad.write_text("{ nope", encoding="utf-8")
    ok, msg = raises(L.load_table, bad, contains="isn't JSON")
    check("table refused: a file that isn't JSON", ok, msg)
    # the Shapes File saved by a text editor in another encoding
    text = L.dump_table(tbl)
    u16 = Path(tmp) / "utf16.json"
    u16.write_bytes(b"\xff\xfe" + text.encode("utf-16-le"))
    t16, msg = attempt(L.load_table, u16)
    check("table saved as UTF-16 with a byte order mark (Notepad, Windows PowerShell): read",
          t16 is not None and t16.shapes == tbl.shapes and t16.sets == tbl.sets, msg)
    ansi = Path(tmp) / "ansi.json"
    ansi.write_bytes(text.replace('"Rhubarb"', '"Rhubarb fran\u00e7ais"').encode("cp1252"))
    ok, msg = raises(L.load_table, ansi, contains="UTF-8")
    check("table refused: a file saved as ANSI with an accented name", ok, msg)
    wav = Path(tmp) / "line.json"
    wav.write_bytes(b"RIFF\x24\xff\xfe\x00WAVEfmt \x10\x00\x00\x00")
    ok, msg = raises(L.load_table, wav, contains="UTF-8")
    check("table refused: a sound file picked by mistake", ok, msg)
    odd = Path(tmp) / "odd.json"
    odd.write_bytes(b"\xff\xfe\x00\xd8\x41")
    ok, msg = raises(L.load_table, odd, contains="UTF-8")
    check("table refused: bytes that only start like UTF-16", ok, msg)

# --- which set a file's names are in
check("Rhubarb's own formats: Rhubarb's letters", L.pick_set(tbl, ["E", "rest"], "Rhubarb TSV") == "Rhubarb")
check("switch file of Preston Blair names", L.pick_set(tbl, ["AI", "MBP", "etc", "rest"], "Moho switch file")
      == "Preston Blair")
check("switch file of Rhubarb letters", L.pick_set(tbl, ["A", "D", "G", "X"], "Moho switch file") == "Rhubarb")
check("switch file of Fleming-Dobbs names", L.pick_set(tbl, ["NLTDR", "EHSZ", "rest"], "Moho switch file")
      == "Fleming-Dobbs")
check("switch file of CMU phonemes", L.pick_set(tbl, ["AA", "HH", "M", "rest"], "Moho switch file") == "CMU 39")
check("names in no set wholly: the set with the most", L.pick_set(tbl, ["AI", "MBP", "zzz"], "") == "Preston Blair")
check("names matched without case", L.pick_set(tbl, ["ai", "Rest"], "") == "Preston Blair")
check("a set chosen by name", L.pick_set(tbl, ["A"], "Rhubarb TSV", "CMU 39") == "CMU 39")
ok, msg = raises(L.pick_set, tbl, ["A"], "", "Klingon", contains="no 'Klingon' set")
check("refused: a set the table hasn't", ok, msg)
shapes, unknown = L.resolve(tbl, "Rhubarb", [L.Cue(0, "A"), L.Cue(0.1, "Q"), L.Cue(0.2, "x")])
check("names to shapes; an unknown name is rest", shapes == ["MBP", "rest", "rest"] and unknown == ["Q"], str(shapes))

# --- on frames
cs = [L.Cue(0.0, "X"), L.Cue(0.5, "D"), L.Cue(0.51, "C"), L.Cue(1.0, "C"), L.Cue(1.5, "A"), L.Cue(2.0, "X")]
shapes, _ = L.resolve(tbl, "Rhubarb", cs)
segs = L.segments(cs, shapes, 24.0, 101)
check("cues on scene frames from the Start Frame; less than half a frame left out; the same shape joins",
      [(s.start, s.end, s.shape) for s in segs] == [(101, 113, "rest"), (113, 137, "E"), (137, 149, "MBP"),
                                                    (149, None, "rest")], str([(s.start, s.end, s.shape) for s in segs]))
check("at 30 fps", [s.start for s in L.segments(cs, shapes, 30.0, 1)] == [1, 16, 46, 61])

# --- blending
long = [L.Segment(10, 20, "AI"), L.Segment(20, 30, "O"), L.Segment(30, None, "rest")]
f = np.arange(0, 41)
for smooth in (1, 2, 3, 4, 6):
    w = L.weights(long, f, smooth)
    before, n = L.blend_range(smooth)
    on = 10 + n - before                     # the first frame AI is fully on
    check(f"Smooth {smooth}: neighbours cross-fade (weights add up to 1 once speaking), full at frame {on}",
          np.allclose(w[f >= on].sum(axis=1), 1) and w[f == on, 0][0] == 1 and w[f == on - 1, 0][0] < 1
          and np.all(w.sum(axis=1) <= 1 + 1e-9))
w = L.weights(long, f, 1)
check("Smooth 1: each shape is on from its own frame (a cut)", w[f == 19, 0][0] == 1 and w[f == 20, 1][0] == 1
      and w[f == 20, 0][0] == 0)
w = L.weights(long, f, 4)
check("Smooth 4: half way at the change, the blend from 2 frames before to 2 after",
      np.isclose(w[f == 20, 0][0], 0.5) and w[f == 18, 0][0] == 1 and w[f == 22, 1][0] == 1)
quick = [L.Segment(10, 20, "E"), L.Segment(20, 21, "MBP"), L.Segment(21, None, "E")]
w = L.weights(quick, f, 4)
check("a shape shorter than the blend doesn't reach full strength, and the mix stays a blend",
      0 < w[:, 1].max() < 0.5 and np.all(w.sum(axis=1) <= 1 + 1e-9), f"peak {w[:, 1].max():.2f}")

ctrl = ["CTRL_C_jaw.ty", "CTRL_L_mouth_funnelU.ty"]
frames, vals = L.curves(tbl, long, ctrl, 2)
jaw = dict(zip(frames.tolist(), vals[:, 0]))
check("curves: from the first blend in to the last blend out", frames[0] == 9 and frames[-1] == 31,
      f"{frames[0]}-{frames[-1]}")
check("curves: a held shape is its pose exactly", np.isclose(jaw[15], tbl.shapes["AI"]["CTRL_C_jaw.ty"])
      and np.isclose(jaw[25], tbl.shapes["O"]["CTRL_C_jaw.ty"]) and np.isclose(jaw[31], 0) and np.isclose(jaw[9], 0))
check("curves: the change is a blend of both", np.isclose(jaw[20], (tbl.shapes["AI"]["CTRL_C_jaw.ty"]
                                                                   + tbl.shapes["O"]["CTRL_C_jaw.ty"]) / 2))
check("curves: no step bigger than the blend allows (no popping)",
      np.abs(np.diff(vals, axis=0)).max() <= 0.55 / 2 + 1e-9, f"largest step {np.abs(np.diff(vals, axis=0)).max():.3f}")
_, half = L.curves(tbl, long, ctrl, 2, strength=0.5)
check("Strength scales the whole mouth", np.allclose(half, vals * 0.5))
_, capped = L.curves(tbl, long, ctrl, 2, strength=2.0, lo=np.array([0.0, 0.0]), hi=np.array([0.8, 0.8]))
check("values stay within the controls' ranges", capped.max() <= 0.8 and np.isclose(capped[:, 0].max(), 0.8))
ok, msg = raises(L.curves, tbl, [], ctrl, 2, contains="No mouth shape")
check("refused: nothing to key", ok, msg)
# a long take: thousands of cues stay quick and right
rng = np.random.default_rng(1)
names = list(tbl.sets["Rhubarb"])
times = np.cumsum(rng.uniform(0.03, 0.3, 4000))
big = [L.Cue(float(s), names[int(rng.integers(len(names)))]) for s in times]
sh, _ = L.resolve(tbl, "Rhubarb", big)
bsegs = L.segments(big, sh, 24.0, 1)
bf, bv = L.curves(tbl, bsegs, tbl.controls(), 3)
check("a long take (4000 cues): every frame keyed, values within the shapes'", len(bf) == bf[-1] - bf[0] + 1
      and bv.min() >= 0 and bv.max() <= 0.8, f"{len(bsegs)} shapes on {len(bf)} frames")

# --- the keys kept
v = np.array([0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 0.5, 0, 0], float)
keep = L.key_points(v)
check("keys where the curve bends; on straight runs none", keep.tolist() == [0, 2, 6, 8, 10, 11], str(keep.tolist()))
check("the kept keys draw the same lines", np.allclose(np.interp(np.arange(len(v)), keep, v[keep]), v))
check("a curve that doesn't move: a key at each end", L.key_points(np.zeros(9)).tolist() == [0, 8])
keep = L.key_points(bv[:, 0])
check("a long take: the kept keys draw the same curve", np.allclose(np.interp(np.arange(len(bf)), keep, bv[keep, 0]),
                                                                    bv[:, 0], atol=1e-4),
      f"{len(keep)} of {len(bf)} frames")

# --- the recording beside the file
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / "line.tsv").write_text(tsv, encoding="utf-8")
    t = L.read_track(d / "line.tsv")
    check("no sound file: none", L.sound_for(t, d / "line.tsv") is None)
    (d / "line.wav").write_bytes(b"RIFF")
    check("a sound of the same name beside the file", L.sound_for(t, d / "line.tsv") == d / "line.wav")
    (d / "hi.wav").write_bytes(b"RIFF")
    (d / "line.json").write_text(js, encoding="utf-8")
    t = L.read_track(d / "line.json")
    check("the sound Rhubarb names, found beside the file when its folder is elsewhere",
          L.sound_for(t, d / "line.json") == d / "hi.wav")
    (d / "bin.tsv").write_bytes(b"\x00\x01\x02")
    ok, msg = raises(L.read_track, d / "bin.tsv", contains="isn't a text file")
    check("refused: a file that isn't text", ok, msg)
    ok, msg = raises(L.read_track, d / "missing.tsv", contains="Couldn't read")
    check("refused: a file that isn't there", ok, msg)
    # Windows PowerShell's > (rhubarb -f tsv line.wav > line.tsv) writes UTF-16 with a byte order mark
    (d / "ps.tsv").write_bytes(b"\xff\xfe" + tsv.replace("\n", "\r\n").encode("utf-16-le"))
    t, msg = attempt(L.read_track, d / "ps.tsv")
    check("TSV saved as UTF-16 with a byte order mark (PowerShell's >): read",
          t is not None and cues(t) == EXPECT + [(0.47, "X")] and t.kind == "Rhubarb TSV", msg)
    (d / "ps.json").write_bytes(b"\xff\xfe" + js.encode("utf-16-le"))
    t, msg = attempt(L.read_track, d / "ps.json")
    check("JSON saved as UTF-16: read", t is not None and cues(t) == EXPECT and t.kind == "Rhubarb JSON", msg)
    (d / "ps.xml").write_bytes(b"\xfe\xff" + xml.encode("utf-16-be"))
    t, msg = attempt(L.read_track, d / "ps.xml")
    check("XML saved as UTF-16, big end first: read", t is not None and cues(t) == EXPECT and t.kind == "Rhubarb XML",
          msg)
    (d / "bom8.tsv").write_bytes(b"\xef\xbb\xbf" + tsv.encode("utf-8"))
    t, msg = attempt(L.read_track, d / "bom8.tsv")
    check("TSV saved as UTF-8 with a byte order mark: read", t is not None and cues(t)[:5] == EXPECT, msg)
    for name, raw in (("bin16.tsv", b"\xff\xfe\x00\x00\x01\x00\x02\x00"), ("odd16.tsv", b"\xff\xfe\x00\xd8\x00"),
                      ("nobom16.tsv", tsv.encode("utf-16-le"))):
        (d / name).write_bytes(raw)
        ok, msg = raises(L.read_track, d / name, contains="isn't a text file")
        check(f"refused: {name}, not text though it starts like UTF-16 (or is UTF-16 without the mark)", ok, msg)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

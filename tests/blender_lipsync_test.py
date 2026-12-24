"""Headless test of Lip Sync Import and Edit Shapes on a real rig (needs Epic's ArchetypeDNA):
blender -b --factory-startup --python-exit-code 1 --python tests/blender_lipsync_test.py -- <ArchetypeDNA folder> <out>

Small lip sync files are made here, in the formats of Rhubarb Lip Sync (TSV, JSON, XML) and Papagayo (Moho switch
file). Imported in Face Board mode they key the board's mouth knobs, in Raw Attributes mode the face root's raw
attributes; the face shows each mouth shape on its frames, blends between them without jumps, and keeps the other
controls' keys and the keys outside the take. Show Shape, Store Shape and Save Shapes File edit the mouth shapes;
a bad file and a refused store change nothing; one undo takes an import back.
"""
import json
import sys
import traceback
import wave
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import faceboard, lipsync, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.ctx import window_override  # noqa: E402
from mfb.core import lipsync as LS  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


def run(op, *args, **kw):
    """An operator's result, or {"ERROR": message} when it reports an error (which raises from Python)."""
    try:
        return op(*args, **kw)
    except RuntimeError as exc:
        return {"ERROR": str(exc).strip().splitlines()[-1]}


def write(name, text):
    p = out / name
    p.write_text(text, encoding="utf-8")
    return p


def silence(path, seconds=3.0):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * int(8000 * seconds))


def gui_at(board, frame, names):
    bpy.context.scene.frame_set(frame)
    g = faceboard.read_gui(board)
    return {n: float(g[GUI.index(n)]) for n in names}


def fcurves(obj):
    ad = obj.animation_data
    return rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad and ad.action else None


def keys(obj, path, index=0):
    fcs = fcurves(obj)
    fc = fcs.find(path, index=index) if fcs is not None else None
    return [] if fc is None else [tuple(round(v, 5) for v in k.co) for k in fc.keyframe_points]


try:
    reset_scene()
    mfb.register()
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = 24, 1.0
    for f in list(out.iterdir()):
        if f.is_file():
            f.unlink()
    scan = scan_folder(folder)
    arm = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="LS", materials=False))
    arm = arm["armatures"]["head"]
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    rt = rig.runtime(arm, "head")
    GUI = list(rt.dna.definition.gui_control_names)
    tbl = LS.load_table()
    JAW, FUNNEL, BROW = "CTRL_C_jaw.ty", "CTRL_L_mouth_funnelU.ty", "CTRL_L_brow_down.ty"
    ai, u = tbl.shapes["AI"], tbl.shapes["U"]

    chans, missing = lipsync.board_channels(board, rt, tbl.controls())
    check("every control of the built-in mouth shapes is a knob of the MetaHuman face board",
          not missing and len(chans) == len(tbl.controls()), f"{len(chans)} knobs, missing {missing}")

    # the user's own keys: a brow (not a mouth control), and the jaw inside and outside the take
    unit = board[faceboard.PROP_UNIT]
    brow = board.pose.bones["CTRL_L_brow_down"]
    jaw = board.pose.bones["CTRL_C_jaw"]
    for f, v in ((1, 0.0), (60, 0.8)):
        brow.location[1] = v * unit
        brow.keyframe_insert("location", index=1, frame=f)
    for f, v in ((30, 0.9), (300, 0.4)):
        jaw.location[1] = v * jaw.id_data[faceboard.PROP_GUI_UNITS][GUI.index(JAW)]
        jaw.keyframe_insert("location", index=1, frame=f)
    brow_before = keys(board, 'pose.bones["CTRL_L_brow_down"].location', 1)

    # --- Rhubarb TSV, Face Board mode: D (AI) from 0.5 s, F (U) from 1.0 s, A, G, H, X ...
    tsv = write("line.tsv", "0.00\tX\n0.50\tD\n1.00\tF\n1.50\tA\n1.75\tG\n2.25\tH\n2.75\tX\n3.00\tX\n")
    silence(out / "line.wav")
    sc.frame_start, sc.frame_end = 1, 50
    bpy.ops.ed.undo_push(message="before Lip Sync Import")
    r = run(bpy.ops.mfb.lip_sync_import, "EXEC_DEFAULT", True, filepath=str(tsv), armature=arm.name, start_frame=10,
            smooth=2)
    check("Rhubarb TSV imported on the face board", r == {"FINISHED"}, r)
    # D at 10 + 0.5 s * 24 = frame 22, F at 34, A at 46, G at 52, H at 64, X at 76
    g = gui_at(board, 28, [JAW, FUNNEL])
    check("mid D (AI): the board holds the AI shape", np.isclose(g[JAW], ai[JAW], atol=1e-4)
          and np.isclose(g[FUNNEL], 0, atol=1e-4), g)
    g = gui_at(board, 40, [JAW, FUNNEL])
    check("mid F (U): the U shape", np.isclose(g[JAW], u[JAW], atol=1e-4) and np.isclose(g[FUNNEL], u[FUNNEL],
                                                                                         atol=1e-4), g)
    sc.frame_set(28)
    check("the rig runs from the board: jawOpen on the face", np.isclose(arm.pose.bones[rig.FACE_ROOT]["jawOpen"],
                                                                        ai[JAW], atol=1e-3),
          arm.pose.bones[rig.FACE_ROOT]["jawOpen"])
    g = gui_at(board, 34, [JAW])
    check("at the change from D to F the two blend", np.isclose(g[JAW], (ai[JAW] + u[JAW]) / 2, atol=1e-3), g)
    track = [gui_at(board, f, [JAW])[JAW] for f in range(5, 85)]
    step = float(np.abs(np.diff(track)).max())
    check("no popping: no frame-to-frame jump bigger than half a change (Smooth 2)", step <= ai[JAW] / 2 + 0.01,
          f"largest step {step:.3f}")
    check("before the take and at its end the mouth is at rest", abs(track[0]) < 1e-4
          and abs(gui_at(board, 77, [JAW])[JAW]) < 1e-4)
    jaw_keys = keys(board, 'pose.bones["CTRL_C_jaw"].location', 1)
    frames = [k[0] for k in jaw_keys]
    check("the jaw: keys where it changes, not on every frame; the user's key in the take replaced, the one after it "
          "kept", 300.0 in frames and 30.0 not in frames and len(frames) < 40, f"{len(frames)} keys")
    check("the brow's keys are left as they were",
          keys(board, 'pose.bones["CTRL_L_brow_down"].location', 1) == brow_before)
    strips = sc.sequence_editor.strips if hasattr(sc.sequence_editor, "strips") else sc.sequence_editor.sequences
    s = strips.get("Lip Sync line")
    check("the recording beside the file is added as a sound strip at the Start Frame",
          s is not None and s.type == "SOUND" and s.frame_start == 10, s and (s.type, s.frame_start))
    check("the frame range takes in the take", sc.frame_start == 1 and sc.frame_end >= 77, (sc.frame_start,
                                                                                            sc.frame_end))
    jaw_after = keys(board, 'pose.bones["CTRL_C_jaw"].location', 1)
    names = (board.name, arm.name)
    with bpy.context.temp_override(**window_override()):
        bpy.ops.ed.undo()
    board, arm = (bpy.data.objects[n] for n in names)
    brow, jaw = board.pose.bones["CTRL_L_brow_down"], board.pose.bones["CTRL_C_jaw"]
    sc = bpy.context.scene
    check("one undo takes the import back", keys(board, 'pose.bones["CTRL_C_jaw"].location', 1)
          == [(30.0, round(0.9 * board[faceboard.PROP_GUI_UNITS][GUI.index(JAW)], 5)),
              (300.0, round(0.4 * board[faceboard.PROP_GUI_UNITS][GUI.index(JAW)], 5))]
          and jaw_after != keys(board, 'pose.bones["CTRL_C_jaw"].location', 1))

    # --- again; Strength and Smooth; importing twice replaces
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(tsv), armature=arm.name, start_frame=10, smooth=4,
            strength=0.5)
    g = gui_at(board, 28, [JAW])
    check("Strength 0.5: half the shape", r == {"FINISHED"} and np.isclose(g[JAW], ai[JAW] / 2, atol=1e-4), g)
    g = gui_at(board, 21, [JAW])
    check("Smooth 4: the shape is on its way a frame before it starts", 0 < g[JAW] < ai[JAW] / 2, g)

    # --- Rhubarb JSON naming its recording in another folder, and XML
    js = write("hello.json", json.dumps({"metadata": {"soundFile": "D:\\elsewhere\\hello.wav", "duration": 1.0},
                                         "mouthCues": [{"start": 0.0, "end": 0.25, "value": "X"},
                                                       {"start": 0.25, "end": 0.75, "value": "E"},
                                                       {"start": 0.75, "end": 1.0, "value": "X"}]}))
    silence(out / "hello.wav", 1.0)
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(js), armature=arm.name, start_frame=100)
    g = gui_at(board, 112, [JAW, FUNNEL])
    check("Rhubarb JSON: E is the rounded O shape", r == {"FINISHED"}
          and np.isclose(g[FUNNEL], tbl.shapes["O"][FUNNEL], atol=1e-4), g)
    strips = sc.sequence_editor.strips if hasattr(sc.sequence_editor, "strips") else sc.sequence_editor.sequences
    check("... its recording found beside the file", strips.get("Lip Sync hello") is not None)
    xml = write("hello.xml", '<?xml version="1.0" encoding="utf-8"?>\n<rhubarbResult><metadata><soundFile>x.wav'
                             '</soundFile><duration>0.50</duration></metadata><mouthCues>'
                             '<mouthCue start="0.00" end="0.25">D</mouthCue><mouthCue start="0.25" end="0.50">X'
                             '</mouthCue></mouthCues></rhubarbResult>\n')
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(xml), armature=arm.name, start_frame=150, sound=False)
    g = gui_at(board, 152, [JAW])
    check("Rhubarb XML", r == {"FINISHED"} and np.isclose(g[JAW], ai[JAW], atol=1e-4), g)

    # --- a file that isn't one: refused, nothing changed
    before = keys(board, 'pose.bones["CTRL_C_jaw"].location', 1)
    bad = write("notes.json", '{"cues": []}')
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(bad), armature=arm.name)
    check("not a lip sync file: refused, saying why, nothing keyed", "ERROR" in r and "mouthCues" in r["ERROR"]
          and keys(board, 'pose.bones["CTRL_C_jaw"].location', 1) == before, r)

    # --- Edit Shapes on the board
    sc.frame_set(400)                                   # past every key: the knobs hold their last keys
    brow.location[1] = 0.5 * unit
    r = run(bpy.ops.mfb.lip_sync_show_shape, armature=arm.name, shape="O")
    g = faceboard.read_gui(board)
    check("Show Shape: the board shows the shape, the brow stays", r == {"FINISHED"}
          and np.isclose(g[GUI.index(FUNNEL)], tbl.shapes["O"][FUNNEL]) and np.isclose(g[GUI.index(JAW)],
                                                                                      tbl.shapes["O"][JAW])
          and np.isclose(g[GUI.index(BROW)], 0.5, atol=1e-4), r)
    r = run(bpy.ops.mfb.lip_sync_store_shape, armature=arm.name, shape="AI")
    check("Store Shape without a Shapes File: refused, saying what to do", "ERROR" in r
          and "Save Shapes File" in r["ERROR"], r)
    mine = out / "my_shapes.json"
    r = run(bpy.ops.mfb.lip_sync_save_shapes, filepath=str(mine))
    check("Save Shapes File writes the table and makes it the Shapes File", r == {"FINISHED"} and mine.is_file()
          and Path(bpy.path.abspath(sc.mfb_lip_sync.shapes_file)) == mine
          and LS.load_table(mine).shapes == tbl.shapes)
    run(bpy.ops.mfb.lip_sync_show_shape, armature=arm.name, shape="AI")
    jaw.location[1] = 0.7 * board[faceboard.PROP_GUI_UNITS][GUI.index(JAW)]
    r = run(bpy.ops.mfb.lip_sync_store_shape, armature=arm.name, shape="AI")
    stored = LS.load_table(mine).shapes["AI"]
    check("Store Shape: the board's mouth becomes the shape (the brow isn't a mouth control)", r == {"FINISHED"}
          and np.isclose(stored[JAW], 0.7, atol=1e-3) and stored["CTRL_L_mouth_upperLipRaise.ty"] == ai[
              "CTRL_L_mouth_upperLipRaise.ty"] and BROW not in stored, stored)
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(tsv), armature=arm.name, start_frame=10)
    g = gui_at(board, 28, [JAW])
    check("the import uses the Shapes File", r == {"FINISHED"} and np.isclose(g[JAW], 0.7, atol=1e-3), g)

    # --- Raw Attributes mode: a Papagayo switch file (Preston Blair names) keys the face root
    sc.mfb_lip_sync.shapes_file = ""
    bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW")
    dat = write("papagayo.dat", "MohoSwitch1\n1 rest\n5 MBP\n9 AI\n21 O\n29 rest\n29 rest\n33 rest\n")
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(dat), armature=arm.name, start_frame=200, strength=0.5)
    root = arm.pose.bones[rig.FACE_ROOT]
    sc.frame_set(214)                                   # AI from file frame 9: scene frame 208, until 228
    check("Papagayo switch file in Raw Attributes mode: jawOpen keyed on the face root", r == {"FINISHED"}
          and np.isclose(root["jawOpen"], ai[JAW] * 0.5, atol=1e-3)
          and keys(arm, f'pose.bones["{rig.FACE_ROOT}"]["jawOpen"]') != [], root["jawOpen"])
    sc.frame_set(224)
    check("... the rounded O shape on its frames (mouthFunnelUL)", np.isclose(root["mouthFunnelUL"],
                                                                             tbl.shapes["O"][FUNNEL] * 0.5, atol=1e-3),
          root["mouthFunnelUL"])
    check("... and no brow attribute keyed", keys(arm, f'pose.bones["{rig.FACE_ROOT}"]["browDownL"]') == [])
    r = run(bpy.ops.mfb.lip_sync_show_shape, armature=arm.name, shape="U")
    check("Show Shape in Raw Attributes mode poses the raw attributes", r == {"FINISHED"}
          and np.isclose(root["mouthLipsPurseUL"], u["CTRL_L_mouth_purseU.ty"], atol=1e-3), root["mouthLipsPurseUL"])
    sc.mfb_lip_sync.shapes_file = str(mine)
    r = run(bpy.ops.mfb.lip_sync_store_shape, armature=arm.name, shape="U")
    check("Store Shape in Raw Attributes mode: refused (it reads the board)", "ERROR" in r
          and "Face Board" in r["ERROR"] and LS.load_table(mine).shapes["U"] == u, r)

    # --- a switch file at another rate
    sc.mfb_lip_sync.shapes_file = ""
    r = run(bpy.ops.mfb.lip_sync_import, filepath=str(dat), armature=arm.name, start_frame=300, dat_fps=12.0)
    sc.frame_set(300 + 16 + 4)                           # AI from file frame 9 at 12 fps: 0.667 s, scene frame 316
    check("Switch File Rate: frames of a 12 fps file land at 24 fps", r == {"FINISHED"}
          and np.isclose(root["jawOpen"], ai[JAW], atol=1e-3), root["jawOpen"])

    # --- a Shapes File edited by hand into something that can't be read: the panel's list (asked for on every
    # redraw of the panel) and the operators say why, without a traceback
    def said(op, **kw):
        try:
            return str(op(**kw))
        except RuntimeError as exc:
            return str(exc).strip()

    good = LS.dump_table(tbl)
    before = keys(arm, f'pose.bones["{rig.FACE_ROOT}"]["jawOpen"]')
    for i, (label, raw, part) in enumerate((
            ("saved as ANSI with an accented name",
             good.replace('"Rhubarb"', '"Rhubarb fran\u00e7ais"').encode("cp1252"), "UTF-8"),
            ("with a version that isn't a number", good.replace('"version": 1', '"version": "1.0"').encode(),
             "version"),
            ("with its sets written as a list", json.dumps({**json.loads(good), "sets": ["Rhubarb"]}).encode(),
             '"sets"'))):
        broken = out / f"broken_{i}.json"
        broken.write_bytes(raw)
        sc.mfb_lip_sync.shapes_file = str(broken)
        try:
            items = lipsync._shape_enum(sc.mfb_lip_sync, bpy.context)
        except Exception as exc:
            items = f"{type(exc).__name__}: {exc}"
        check(f"a Shapes File {label}: the panel's list says it can't be read, and why", isinstance(items, list)
              and len(items) == 1 and items[0][0] == "NONE" and part in items[0][2], items)
        msg = said(bpy.ops.mfb.lip_sync_save_shapes, filepath=str(out / "copy.json"))
        check("... Save Shapes File reports it and writes nothing", "Traceback" not in msg and part in msg
              and not (out / "copy.json").exists(), msg.splitlines()[-1])
        msg = said(bpy.ops.mfb.lip_sync_import, filepath=str(tsv), armature=arm.name, start_frame=300)
        check("... Import Lip Sync reports it and keys nothing", "Traceback" not in msg and part in msg
              and keys(arm, f'pose.bones["{rig.FACE_ROOT}"]["jawOpen"]') == before, msg.splitlines()[-1])
    sc.mfb_lip_sync.shapes_file = ""
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if results and all(results) else 1)
